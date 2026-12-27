# Multi-Domain Fraud Detection with DeBERTa-v3 and LoRA

Scores text for fraud in seven domains: phishing emails, fake news, political statements, product
reviews, job scams, SMS and Twitter rumours. One frozen DeBERTa-v3 backbone carries a shared LoRA
adapter and a small extra adapter per domain.

- Dataset: [DIFrauD](https://huggingface.co/datasets/redasers/difraud) (95,854 texts)
- Product overview: [PDF](./Fraud%20detector%20.pdf)
- Related: [frontend](https://github.com/SemerNahdi/Fraud-Dector-Frontend---PhantomRisk),
  [Gmail extension](https://github.com/SemerNahdi/gmail-phishing-extension)

## Quick start

Run everything from this folder. An NVIDIA GPU is used if there is one, otherwise the CPU; see
[Hardware](#hardware).

```bash
python install.py                        # picks the PyTorch build for this computer

python -m fraud_detector.cli download    # pinned dataset revision -> data/raw/
python -m fraud_detector.cli prepare     # validate, clean, deduplicate, split -> data/processed/
python -m fraud_detector.cli baseline    # word-count baseline on the same splits (CPU, minutes)
python -m fraud_detector.cli train       # all stages -> artifacts/bundle/
python -m fraud_detector.cli evaluate    # test metrics -> artifacts/bundle/test_metrics.json
python -m fraud_detector.cli export      # ONNX, checked against PyTorch
python -m fraud_detector.cli predict "URGENT: verify your account"
python -m fraud_detector.cli serve       # http://127.0.0.1:8000/docs
```

If training is interrupted, run `train` again: it continues from the last checkpoint, at most a minute
of training earlier, and gives the same weights as an uninterrupted run (bit-identical on CPU; GPU
kernels can differ slightly). `train --restart` starts over. For long runs see
[Running unattended](#running-unattended).

## Hardware

Nothing has to be set. `python -m fraud_detector.cli hardware` shows what was found.

| Computer | What training does |
|---|---|
| NVIDIA GPU | Uses it, with bf16 or fp16. An experiment on several GPUs trains one run on each. |
| No NVIDIA GPU | Uses all physical CPU cores, and bf16 if the CPU computes in it natively. An experiment first measures for about a minute how many trainings to run side by side, within the free memory. |
| NVIDIA GPU that PyTorch cannot use | Stops and says how to fix it, instead of silently using the CPU. |

- The measurement is kept in `runs/experiment/hardware.json`. It is repeated on another computer, or if
  memory was the limit and more is free on a later start. A training needs about 2.3 GB; close other
  programs before starting.
- Keep a laptop plugged in: on battery, the same work took about twice as long.
- While training on Windows, the computer does not go to sleep by itself. Closing a laptop's lid still can.
- To decide yourself: `train.device`, `train.threads`, `train.precision`, `experiment.parallel_runs`.
- Integrated Intel and AMD GPUs are not used.

A full training is at most 8 passes over 10 million tokens, plus validation. On a 12-core laptop CPU
(Core Ultra 7 255U, about 1,100 tokens/s) that is up to a day, and up to 6 days for the 6 trainings of
the default experiment. Early stopping can end it sooner. `--set experiment.seeds=[1]` runs a third
of it; add the other seeds later by running with all of them, and finished runs are kept.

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
| Splits | Copies of a message (same text up to digits, links, punctuation and small edits) always stay in one split. `data.split_strategy` can select the publisher's split instead; see [Experiments](#experiments). |
| Entity splits | DIFrauD has no sender or speaker column. If you add a `group_id` field to the raw rows, rows sharing it also stay together. |
| Imbalance | Class weights balanced within each domain and capped. `train.focal_gamma=2` switches to focal loss. |
| Long texts | The first 75% and last 25% of the token budget are kept. Budgets are per domain. |
| Pooling | Mean over the text's tokens. |
| Batching | Similar lengths together, padded to the longest row. `train.batch_size` rows per optimizer step, split into forward passes of at most `train.max_batch_tokens` padded tokens. Running out of memory splits batches further; learning is unaffected. |
| Threshold | Per domain, the cut with the best mean F1 of both classes. Fraud F1 alone would flag nearly every political statement, because most of them are labelled fraud. |
| Precision | `auto`: bf16 where the GPU supports it natively, fp16 otherwise (e.g. T4). On a CPU: bf16 if native, otherwise fp32. |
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

## Experiments

One command trains and scores every combination of split, variant and seed, and writes
`runs/experiment/results.md` and `results.json`:

```bash
python -m fraud_detector.cli experiment --baseline-only    # word-count model only, no GPU
python -m fraud_detector.cli run                           # 3 seeds x 2 splits = 6 full trainings
```

`run` is `experiment` under a supervisor that restarts it after failures. It also downloads and prepares
the data.

Run it again after an interruption: finished runs are skipped, the current one resumes, and a failed
run is retried. Tables are updated after every run. A folder that holds runs with other settings is
refused, so give each new experiment its own `experiment.directory`.

| Split | Contents |
|---|---|
| `published` | DIFrauD exactly as released, for comparison with published results. Its training data contains near-copies of test rows. |
| `official` | The same test set, but training and validation rows that copy it are removed. |
| `group` | Our own leak-free split, the default for `prepare`. Not in an experiment unless listed. |

The rows of a split are identical for all seeds; a seed changes only the training. Ablations are named
lists of setting changes, and the first one is the reference for the others:

```yaml
experiment:
  seeds: [1, 2, 3, 4, 5]
  splits: [published, official, group]
  variants:
    stacked: []
    rank_32: [model.lora_r=32, model.lora_alpha=64]
    focal: [train.focal_gamma=2]
```

The tables contain, per split: mean and standard deviation over seeds, 95% paired bootstrap intervals for
the differences between systems, and scores per domain. With both `published` and `official`, they
also show how much training on near-copies raises the scores on the same test rows: for the
word-count model, fraud F1 rises by 0.018 [0.008, 0.030], mostly on job scams. The bootstrap resamples whole groups of near-copies as well as seeds. For comparison
with papers use *Fraud F1 (untuned)* on `published`: PreXIA
([Boumber et al., 2024](https://aclanthology.org/2024.lrec-main.468/)) reports 0.864 there, from one
seed. *Flag everything* is included because on some domains it is hard to beat.

## Running unattended

```bash
python -m fraud_detector.cli run          # the experiment
python -m fraud_detector.cli run train    # one training, after `download` and `prepare`
```

Whatever happens, the way to continue is the same command again, with the same settings.

| Event | What happens |
|---|---|
| Power cut, reboot, killed process | Run the command again. At most `train.checkpoint_minutes` (1) of training is repeated. |
| Ctrl+C, shutdown signal | The current step is saved, then it stops. A second Ctrl+C stops at once. |
| Crash, GPU error, killed for memory | Restarted automatically. After 6 crashes in a row without a new checkpoint it stops and points to the log. |
| Hang | Restarted after 30 minutes without any progress (`--stall-minutes`). |
| Connection lost | Training does not use the network. Downloads are retried until the connection is back. |
| SSH session or terminal closed | Linux: keeps running. Windows: closing the window stops it like a reboot. |
| Out of memory | The batch is split into smaller passes and training goes on; learning is unaffected. |
| GPU missing after a reboot | Waits and retries instead of continuing on the CPU. `train.device=cpu` overrides this. |
| Disk full | Training goes on and saves again when there is space. |
| Damaged file | Detected by checksum. Checkpoints fall back to the previous one; data, results and the backbone are made or fetched again. |
| Supervisor killed | Its trainings save and stop within seconds, so the command can be started again at once. |
| One of several parallel trainings crashes | It restarts by itself while the others go on. If it gets nowhere, it is tried again alone at the end. |
| Started twice | The second process refuses to run. |
| Different settings or data | Refused, so results never mix. Memory, worker, device and checkpoint settings may change midway. |

Everything the run prints is also in `runs/experiment/log.jsonl`. Losing the disk itself is not covered: copy
`runs/experiment/` elsewhere now and then.

To continue by itself after a reboot, let the system start the same command. Linux (`crontab -e`):

```
@reboot cd /path/to/this/folder && /path/to/python -m fraud_detector.cli run
```

Windows: in Task Scheduler, create a task with the trigger *At startup*, the program
`C:\path\to\python.exe`, the arguments `-m fraud_detector.cli run`, *Start in* set to this folder, and
*Stop the task if it runs longer than* switched off. Remove the entry when the experiment is finished.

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
  training/        losses, loop, checkpoint, interrupt, pipeline
  evaluation/      metrics, calibration, scoring, baseline, bootstrap
  experiment/      multi-seed, multi-split runner, parallel trainings, results tables
  inference/       bundle, predictor, export, api
  hardware.py      device, cores and memory; plan for parallel trainings (benchmark.py)
  fast.py          faster attention and CPU dropout, same results and parameters
  files.py         power-loss-safe writes, locking
  network.py       download retries
  supervisor.py    restarts for unattended runs
  cli.py
install.py         installs everything with the right PyTorch build
tests/             offline; a tiny random DeBERTa trained on all seven domains
notebooks/         exploratory analysis (pip install -e .[eda])
```

Run the tests with `python -m pytest`.
