import json
from collections import Counter

import numpy as np
import pytest

from fraud_detector.config import DOMAINS, SPLITS, DataConfig
from fraud_detector.data.dataset import (
    BucketBatchSampler,
    Collator,
    class_weights,
    eval_batches,
    pad,
)
from fraud_detector.data.ingest import Example, load_raw
from fraud_detector.data.prepare import load_prepared
from fraud_detector.data.preprocess import clean_text, encode
from fraud_detector.data.split import assert_no_leakage, assign_groups, assign_splits
from fraud_detector.errors import DataError
from fraud_detector.model import load_tokenizer


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Win £500 & 20% off: $5,000!", "Win £500 & 20% off: $5,000!"),
        ("<p>Hello</p><p>World</p>", "Hello World"),
        ("see https://bit.ly/x?a=1 now", "see <URL> now"),
        ("mail Bob <bob@corp.example.com>", "mail Bob < <EMAIL> >"),
        ("RT @someone: news", "RT <USER> : news"),
        ("if a < b and b > c", "if a < b and b > c"),
        ("ver\u200bify\ud83d me", "verify me"),
        ("  \n\t ", ""),
    ],
)
def test_clean_text(raw, expected):
    assert clean_text(raw) == expected


def test_clean_text_bounds_huge_documents():
    assert len(clean_text("a" * 1_000_000)) < 31_000


def test_long_documents_keep_both_ends(backbone_dir):
    tokenizer = load_tokenizer(str(backbone_dir))
    text = "urgent " + "wordaa " * 100 + "prize"
    (ids,) = encode(tokenizer, [text], [16])
    assert len(ids) == 16
    assert tokenizer.convert_ids_to_tokens(ids[:2].tolist()) == ["[CLS]", "urgent"]
    assert tokenizer.convert_ids_to_tokens(ids[-2:].tolist()) == ["prize", "[SEP]"]


def test_padding_is_dynamic_and_masked():
    batch = pad([np.arange(1, 4), np.arange(1, 11)], pad_id=0)
    assert batch["input_ids"].shape == (2, 16)
    assert batch["attention_mask"].sum(dim=1).tolist() == [3, 10]


def _examples(texts, domain="sms", entity=None):
    return [Example(t, i % 2, domain, "train", entity) for i, t in enumerate(texts)]


def _groups(examples):
    return assign_groups(examples, [clean_text(e.text) for e in examples], 0.8)


def test_near_copies_share_a_group():
    long = " ".join(f"token{chr(97 + i % 26)}{chr(97 + i // 26)}" for i in range(80))
    a, b, c, d, e = _groups(
        _examples(
            [
                "You won $500! Call 0800 111 now",
                "you WON $900 call 0800 222 now!!",
                "See you at lunch tomorrow then",
                long,
                long.replace("tokenab", "changed"),
            ]
        )
    )
    assert a == b
    assert d == e
    assert len({a, c, d}) == 3


def test_rows_of_one_entity_share_a_group():
    examples = _examples(["first message here", "something else entirely"], entity="sender-1")
    assert len(set(_groups(examples))) == 1


def test_messages_without_words_are_not_lumped_together():
    assert len(set(_groups(_examples(["!!!", "???"])))) == 2


@pytest.mark.parametrize("strategy", ["group", "official"])
def test_splits_never_separate_a_group(strategy):
    rng = np.random.default_rng(0)
    examples = [
        Example(str(i), i % 2, d, SPLITS[rng.choice(3, p=[0.8, 0.1, 0.1])])
        for d in DOMAINS
        for i in range(300)
    ]
    groups = [i // 6 * 6 + i % 2 for i in range(len(examples))]  # three same-label rows each
    splits = assign_splits(examples, groups, DataConfig(split_strategy=strategy), seed=1)
    members = {s: {g for g, x in zip(groups, splits, strict=True) if x == s} for s in SPLITS}
    assert_no_leakage(members)
    if strategy == "group":
        counts = Counter((e.domain, e.label, s) for e, s in zip(examples, splits, strict=True))
        for domain in DOMAINS:
            for label in (0, 1):
                assert counts[(domain, label, "test")] == 15


def test_leakage_check_fires():
    with pytest.raises(DataError, match="both train and test"):
        assert_no_leakage({"train": {1, 2}, "validation": {3}, "test": {2}})


def test_prepared_data_covers_all_domains(make_config, tmp_path):
    rows, _ = load_prepared(make_config(tmp_path).paths.processed_dir)
    for split in SPLITS:
        assert {(r["domain"], r["label"]) for r in rows[split]} == {
            (d, y) for d in DOMAINS for y in (0, 1)
        }


@pytest.mark.parametrize(
    "line",
    ['{"text": "x", "label": 2}', '{"text": "x", "label": true}', '{"label": 1}', "not json", "[]"],
)
def test_invalid_rows_name_file_and_line(tmp_path, line):
    for domain in DOMAINS:
        (tmp_path / domain).mkdir()
        for split in SPLITS:
            good = json.dumps({"text": "fine", "label": 0})
            (tmp_path / domain / f"{split}.jsonl").write_text(f"{good}\n{line}\n")
    with pytest.raises(DataError, match=r"train\.jsonl:2"):
        load_raw(tmp_path)


def test_a_missing_domain_is_an_error(tmp_path):
    with pytest.raises(DataError, match="Missing raw files"):
        load_raw(tmp_path)


def test_tampered_prepared_data_is_rejected(make_config, tmp_path):
    source = make_config(tmp_path).paths.processed_dir
    for file in source.iterdir():
        (tmp_path / file.name).write_bytes(file.read_bytes())
    with (tmp_path / "test.jsonl").open("a") as handle:
        handle.write("{}\n")
    with pytest.raises(DataError, match="does not match its manifest"):
        load_prepared(tmp_path)


def test_class_weights_balance_each_domain_and_average_one():
    rows = [{"domain": "sms", "label": int(i < 2)} for i in range(10)]
    rows += [{"domain": "job_scams", "label": int(i < 1)} for i in range(1000)]
    weights = class_weights(rows, cap=10.0)
    assert weights[("sms", 1)] * 2 == pytest.approx(weights[("sms", 0)] * 8)
    assert weights[("job_scams", 1)] / weights[("job_scams", 0)] < 25  # capped, not 999
    total = weights[("job_scams", 1)] + 999 * weights[("job_scams", 0)]
    assert total / 1000 == pytest.approx(1.0)


def test_token_budget_splits_batches_without_losing_rows():
    lengths = [10, 12, 90, 100]
    batch = [(np.full(n, n), n % 2, 0, 1.0) for n in lengths]
    parts = Collator(pad_id=0, max_tokens=208)(batch)
    assert [tuple(p["input_ids"].shape) for p in parts] == [(2, 16), (2, 104)]
    assert [n for p in parts for n in p["attention_mask"].sum(1).tolist()] == lengths
    assert len(Collator(pad_id=0, max_tokens=8)(batch)) == 4  # never below one row

    sizes = np.array([500, 8, 30, 30, 9, 16])
    batches = eval_batches(sizes, np.arange(6), max_tokens=512)
    assert sorted(i for b in batches for i in b) == list(range(6))
    assert [len(b) for b in batches] == [1, 5]


def test_sampler_covers_each_row_once_and_resumes_mid_epoch():
    lengths = np.random.default_rng(0).integers(1, 100, 103)
    sampler = BucketBatchSampler(np.arange(103), lengths, batch_size=8, seed=3)
    sampler.set_position(epoch=2)
    full = list(sampler)
    assert sorted(i for batch in full for i in batch) == list(range(103))
    sampler.set_position(epoch=2, start_batch=5)
    assert list(sampler) == full[5:]
    sampler.set_position(epoch=3)
    assert list(sampler) != full
