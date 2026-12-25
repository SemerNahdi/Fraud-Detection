# Multi-Domain Fraud Detection with DeBERTa-v3 and LoRA

Scores text for fraud in seven domains: phishing emails, fake news, political statements, product
reviews, job scams, SMS and Twitter rumours. One frozen DeBERTa-v3 backbone carries a shared LoRA
adapter and a small extra adapter per domain.

- Dataset: [DIFrauD](https://huggingface.co/datasets/redasers/difraud) (95,854 texts)
- Product overview: [PDF](./Fraud%20detector%20.pdf)
- Related: [frontend](https://github.com/SemerNahdi/Fraud-Dector-Frontend---PhantomRisk),
  [Gmail extension](https://github.com/SemerNahdi/gmail-phishing-extension)

## Quick start

Run everything from this folder. Training needs a CUDA GPU to finish in reasonable time.

```bash
pip install -r requirements.txt

python -m fraud_detector.cli download    # pinned dataset revision -> data/raw/
python -m fraud_detector.cli prepare     # validate, clean, deduplicate, split -> data/processed/
python -m fraud_detector.cli baseline    # word-count baseline on the same splits (CPU, minutes)
python -m fraud_detector.cli train       # all stages -> artifacts/bundle/
python -m fraud_detector.cli evaluate    # test metrics -> artifacts/bundle/test_metrics.json
python -m fraud_detector.cli export      # ONNX, checked against PyTorch
python -m fraud_detector.cli predict "URGENT: verify your account"
python -m fraud_detector.cli serve       # http://127.0.0.1:8000/docs
```

If training is interrupted, run `train` again: it continues from the last evaluation and gives the
same weights as an uninterrupted run (bit-identical on CPU; GPU kernels can differ slightly). `train --restart` starts over.

## Configuration

Every setting, domain and default is in [`config.py`](src/fraud_detector/config.py). Override with
a YAML file, or per setting; unknown names are errors.

```bash
python -m fraud_detector.cli --config configs/deberta_base.yaml --set train.batch_size=16 train
```

## How it works

```
text -> clean -> tokenize -> DeBERTa-v3 (frozen)
                              + shared adapter --------------------> domain classifier (routing)
                              + shared adapter + domain adapter ---> fraud head -> calibration
```

1. **Shared stage.** The shared adapter, a fraud head and a domain classifier train on all domains.
   Loss: `0.7 * fraud + 0.3 * domain`.
2. **Domain stages.** The shared adapter is frozen. Each domain trains its own adapter and head on
   top of it, starting from exactly the shared model's behaviour. If training never beats that
   starting point on validation data, the domain keeps it.
3. **Calibration.** Per domain, validation data sets the mapping from scores to probabilities and
   the decision threshold.

| Topic | Choice |
|---|---|
| Splits | Copies of a message (same text up to digits, links, punctuation and small edits) always stay in one split. `data.split_strategy=official` keeps the publisher's test set and drops training rows that copy it. |
| Entity splits | DIFrauD has no sender or speaker column. If you add a `group_id` field to the raw rows, rows sharing it also stay together. |
| Imbalance | Class weights balanced within each domain and capped. `train.focal_gamma=2` switches to focal loss. |
| Long texts | The first 75% and last 25% of the token budget are kept. Budgets are per domain. |
| Pooling | Mean over the text's tokens. |
| Batching | Similar lengths together, padded to the longest row. `train.batch_size` rows per optimizer step, split into forward passes of at most `train.max_batch_tokens` padded tokens. If the GPU runs out of memory, lower the token budget: learning is unaffected. |
| Threshold | Per domain, the cut with the best mean F1 of both classes. Fraud F1 alone would flag nearly every political statement, because most of them are labelled fraud. |
| Precision | `auto`: bf16 where the GPU supports it natively, fp16 otherwise (e.g. T4), fp32 on CPU. |
| Model selection | Mean average precision over domains, plus routing recall in the shared stage. |

## Scores to beat

`baseline` trains TF-IDF and a linear SVM per domain, then calibrates and scores them like the real
model. Fraud scores on the test split of the default `prepare` settings:

| Domain | F1 | Average precision |
|---|---|---|
| phishing | 0.981 | 0.996 |
| fake_news | 0.937 | 0.986 |
| political_statements | 0.694 | 0.767 |
| product_reviews | 0.622 | 0.707 |
| job_scams | 0.736 | 0.806 |
| sms | 0.955 | 0.984 |
| twitter_rumours | 0.811 | 0.883 |
| **macro** | **0.819** | **0.876** |

The transformer has most to add on political statements, product reviews, job scams and Twitter.

`evaluate` reports precision, recall, F1, average precision, ROC-AUC, expected calibration error and
Brier score per domain, as a macro average over domains and as a micro average over all rows. It
does so for the shared model and the domain adapters, before and after calibration, and reports
domain routing accuracy.

## Inference

`predict` and `serve` accept `--backend torch` (default), `onnx` or `onnx-int8`. One ONNX file
serves all domains. `onnx-int8` quantizes only the embedding table: about half the size, similar
speed. `export` refuses an ONNX file that disagrees with PyTorch and drops an int8 file that changes
more than 2% of decisions.

| Route | Purpose |
|---|---|
| `POST /v1/predict` | Detect each text's domain, then score it |
| `POST /v1/predict/{domain}` | Score texts from a known domain |
| `GET /health` | Status and domain list |

```json
{"texts": ["URGENT: verify your account"]}
```

Each prediction has `domain`, `domain_confidence`, `fraud_probability`, `threshold` and `is_fraud`.
The API has no authentication and listens on localhost only; put it behind a gateway before exposing
it. Allowed browser origins are set in `serve.cors_origins`.

## Layout

```
src/fraud_detector/
  config.py        domains, labels, hyperparameters, paths
  data/            ingest, preprocess, split, prepare, dataset (batching and padding)
  model.py         backbone, stacked adapters, heads
  training/        losses, loop, checkpoint, pipeline
  evaluation/      metrics, calibration, scoring, baseline
  inference/       bundle, predictor, export, api
  cli.py
tests/             offline; a tiny random DeBERTa trained on all seven domains
notebooks/         exploratory analysis (pip install -e .[eda])
```

Run the tests with `python -m pytest`.
