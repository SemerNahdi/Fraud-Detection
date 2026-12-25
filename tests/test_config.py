import pytest

from fraud_detector.config import DOMAINS, load_config
from fraud_detector.errors import ConfigError


def test_seven_domains_in_the_original_order():
    # Saved domain heads depend on this order.
    assert DOMAINS == (
        "phishing",
        "fake_news",
        "political_statements",
        "product_reviews",
        "job_scams",
        "sms",
        "twitter_rumours",
    )


def test_overrides_beat_yaml_and_keep_other_defaults(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text("train: {batch_size: 4, seed: 7}\ndata: {max_length: {sms: 64}}")
    cfg = load_config(path, ["train.batch_size=16"])
    assert (cfg.train.batch_size, cfg.train.seed) == (16, 7)
    assert cfg.data.max_length["sms"] == 64
    assert cfg.data.max_length["phishing"] == 256


@pytest.mark.parametrize(
    "override",
    ["train.bach_size=4", "train.batch_size=0", "no_equals", "data.max_length.unknown=64"],
)
def test_bad_overrides_are_rejected(override):
    with pytest.raises(ConfigError):
        load_config(overrides=[override])
