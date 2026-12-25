import pytest
import torch
import torch.nn.functional as F

from fraud_detector.config import DOMAINS, SHARED
from fraud_detector.model import MultiDomainFraudModel
from fraud_detector.training.losses import fraud_loss


@pytest.fixture
def model(make_config, tmp_path):
    torch.manual_seed(0)
    return MultiDomainFraudModel.create(make_config(tmp_path).model).eval()


@pytest.fixture
def inputs():
    ids = torch.randint(4, 100, (3, 12), generator=torch.Generator().manual_seed(0))
    return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}


def test_half_precision_checkpoints_load_as_float32(model):
    assert {p.dtype for p in model.parameters()} == {torch.float32}


@pytest.mark.parametrize("variant", [SHARED, *DOMAINS])
def test_a_stage_trains_only_its_own_parameters(model, variant):
    model.prepare_stage(variant)
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert trainable == set(model.variant_state(variant))
    assert any("lora_A" in n for n in trainable)
    assert all(f".{variant}." in n or n.startswith("domain_head.") for n in trainable)
    # Scoring another variant mid-stage must not change what is trainable.
    model.activate(SHARED)
    model.activate("sms")
    assert {n for n, p in model.named_parameters() if p.requires_grad} == trainable


@torch.no_grad()
def test_domain_adapters_stack_on_the_shared_adapter(model, inputs):
    model.prepare_stage(SHARED)
    before = model(**inputs).fraud_logits
    for name, tensor in model.variant_state(SHARED).items():
        if "lora_B" in name:
            tensor.normal_(std=0.5)
    shared = model(**inputs).fraud_logits
    assert not torch.allclose(before, shared)
    # An untrained domain adapter starts exactly at the shared model...
    model.prepare_stage("sms")
    assert torch.allclose(model(**inputs).fraud_logits, shared, atol=1e-6)
    # ...and still depends on the shared adapter afterwards.
    for name, tensor in model.variant_state(SHARED).items():
        if "lora_B" in name:
            tensor.zero_()
    assert not torch.allclose(model(**inputs).fraud_logits, shared, atol=1e-4)


@torch.no_grad()
def test_padding_does_not_change_logits(model, inputs):
    padded = {k: F.pad(v, (0, 20)) for k, v in inputs.items()}
    for plain, wide in zip(model(**inputs), model(**padded), strict=True):
        assert torch.allclose(plain, wide, atol=1e-4)


def test_class_weights_survive_single_class_batches():
    logits, labels = torch.zeros(4, 2), torch.ones(4, dtype=torch.long)
    weighted = fraud_loss(logits, labels, torch.full((4,), 5.0))
    assert weighted.item() == pytest.approx(5 * F.cross_entropy(logits, labels).item())


def test_focal_loss_discounts_easy_rows():
    logits = torch.tensor([[-4.0, 4.0], [0.0, 0.0]])
    labels, weights = torch.ones(2, dtype=torch.long), torch.ones(2)
    easy = fraud_loss(logits[:1], labels[:1], weights[:1], 2.0) / fraud_loss(
        logits[:1], labels[:1], weights[:1]
    )
    hard = fraud_loss(logits[1:], labels[1:], weights[1:], 2.0) / fraud_loss(
        logits[1:], labels[1:], weights[1:]
    )
    assert easy < 0.01 < hard
