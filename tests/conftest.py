"""Offline fixtures: a tiny random DeBERTa and synthetic raw data for all seven domains."""

import json
import random

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import DebertaV2Config, DebertaV2Model, PreTrainedTokenizerFast

from fraud_detector.config import DOMAINS, SPLITS, load_config
from fraud_detector.data.prepare import prepare
from fraud_detector.training.pipeline import train

TOPICS = {
    "phishing": "mailbox webmail password quota",
    "fake_news": "government president reporters nation",
    "political_statements": "senator taxes congress voted",
    "product_reviews": "bought product stars quality",
    "job_scams": "position salary resume hiring",
    "sms": "txt mobile ringtone lol",
    "twitter_rumours": "breaking retweet hashtag witness",
}
FRAUD_WORDS = "urgent winner claim prize verify wire".split()
HONEST_WORDS = "meeting regular schedule normal report usual".split()
FILLER = [f"word{chr(97 + i)}{chr(97 + j)}" for i in range(8) for j in range(26)]


def message(rng: random.Random, domain: str, label: int) -> str:
    cues = FRAUD_WORDS if label else HONEST_WORDS
    words = rng.choices(TOPICS[domain].split(), k=6) + rng.choices(cues, k=6)
    words += rng.choices(FILLER, k=rng.randint(0, 6))
    rng.shuffle(words)
    return " ".join(words)


@pytest.fixture(scope="session")
def raw_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp("raw")
    rng = random.Random(0)
    for domain in DOMAINS:
        (root / domain).mkdir()
        fraud_rate = 0.25 if domain == "job_scams" else 0.5
        for split, size in zip(SPLITS, (120, 20, 20), strict=True):
            labels = [int(i < size * fraud_rate) for i in range(size)]
            rows = [{"text": message(rng, domain, y), "label": y} for y in labels]
            lines = "\n".join(json.dumps(r) for r in rows)
            (root / domain / f"{split}.jsonl").write_text(lines, encoding="utf-8")
    return root


@pytest.fixture(scope="session")
def backbone_dir(tmp_path_factory):
    path = tmp_path_factory.mktemp("backbone")
    words = " ".join(TOPICS.values()).split() + FRAUD_WORDS + HONEST_WORDS + FILLER
    specials = ["[PAD]", "[CLS]", "[SEP]", "[UNK]"]
    vocabulary = {w: i for i, w in enumerate([*specials, *dict.fromkeys(words)])}
    tokenizer = Tokenizer(models.WordLevel(vocabulary, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        pad_token="[PAD]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        unk_token="[UNK]",
    ).save_pretrained(path)
    torch.manual_seed(0)
    # The options deberta-v3 uses, at toy size.
    config = DebertaV2Config(
        vocab_size=len(vocabulary),
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=128,
        # Large random weights: a frozen backbone must pass on enough signal to learn from.
        initializer_range=0.3,
        max_position_embeddings=512,
        relative_attention=True,
        position_buckets=32,
        norm_rel_ebd="layer_norm",
        share_att_key=True,
        pos_att_type=["p2k", "k2p"],
        position_biased_input=False,
        max_relative_positions=-1,
        type_vocab_size=0,
        pad_token_id=0,
    )
    # float16 on disk, like the published checkpoint.
    DebertaV2Model(config).half().save_pretrained(path)
    return path


@pytest.fixture(scope="session")
def make_config(raw_dir, backbone_dir, tmp_path_factory):
    processed = tmp_path_factory.mktemp("processed")

    def build(root, *overrides):
        settings = {
            "paths.raw_dir": raw_dir,
            "paths.processed_dir": processed,
            "paths.checkpoint_dir": root / "checkpoints",
            "paths.bundle_dir": root / "bundle",
            "model.backbone": backbone_dir,
            "train.shared.epochs": 8,
            "train.shared.learning_rate": 0.01,
            "train.domain_loss_weight": 0.5,
            "train.domain.epochs": 2,
            "train.domain.evals_per_epoch": 1,
            "train.shared.evals_per_epoch": 1,
        }
        return load_config(
            overrides=[f"{k}={str(v).replace(chr(92), '/')}" for k, v in settings.items()]
            + list(overrides)
        )

    prepare(build(processed))
    return build


@pytest.fixture(scope="session")
def trained(make_config, tmp_path_factory):
    """A config whose bundle has been trained on all seven domains."""
    cfg = make_config(tmp_path_factory.mktemp("run"))
    train(cfg)
    return cfg
