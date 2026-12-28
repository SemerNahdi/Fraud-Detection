"""Device detection, the benchmark-based plan, parallel training and the faster modules."""

import copy
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from fraud_detector import fast, hardware
from fraud_detector.config import SHARED, ModelConfig, with_overrides
from fraud_detector.errors import ConfigError, TemporaryError
from fraud_detector.experiment import parallel, runner
from fraud_detector.hardware import Plan, make_plan, pick_device
from fraud_detector.model import MultiDomainFraudModel

CPU = torch.device("cpu")


@pytest.fixture(scope="module")
def pair(backbone_dir):
    """The same model with the library's modules and with the fast ones."""
    torch.manual_seed(0)
    plain = MultiDomainFraudModel.create(ModelConfig(backbone=str(backbone_dir)))
    for name, parameter in plain.named_parameters():
        if "lora_B" in name:
            torch.nn.init.normal_(parameter, std=0.1)
    quick = fast.accelerate(copy.deepcopy(plain), CPU)
    for model in (plain, quick):
        model.prepare_stage(SHARED)
        model.eval()
    return plain, quick


@pytest.mark.parametrize("length", [1, 7, 40, 200])  # 200 exceeds the 32 position buckets
def test_fast_attention_changes_nothing(pair, length):
    plain, quick = pair
    assert any(type(m) is fast._FastAttention for m in quick.modules())
    ids = torch.randint(4, 100, (3, length))
    mask = torch.ones_like(ids)
    mask[1, (length + 1) // 2 :] = 0
    logits = []
    for model in pair:
        model.zero_grad()
        output = model(ids, mask)
        (output.fraud_logits.square().sum() + output.domain_logits.square().sum()).backward()
        logits.append(output.fraud_logits)
    assert torch.allclose(*logits, atol=1e-4, rtol=1e-4)
    for (name, a), b in zip(plain.named_parameters(), quick.parameters(), strict=True):
        if a.requires_grad:
            assert (a.grad - b.grad).norm() <= 1e-3 * a.grad.norm() + 1e-6, name


def test_fast_dropout_drops_the_right_share_and_follows_the_seed():
    dropout = fast.accelerate(torch.nn.Sequential(torch.nn.Dropout(0.2)), CPU)
    x = torch.ones(1001, 997)
    torch.manual_seed(1)
    first, second = dropout(x), dropout(x)
    torch.manual_seed(1)
    assert torch.equal(dropout(x), first) and not torch.equal(first, second)
    assert (first == 0).float().mean().item() == pytest.approx(0.2, abs=0.002)
    assert first.mean().item() == pytest.approx(1, abs=0.003)
    assert torch.equal(dropout.eval()(x), x)


def fake_gpu(monkeypatch, *, listed, build=None):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.version, "cuda", build)
    monkeypatch.setattr(hardware, "nvidia_gpus", lambda: listed)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)


def test_without_a_gpu_the_cpu_is_used(monkeypatch):
    fake_gpu(monkeypatch, listed=())
    assert pick_device() == CPU
    with pytest.raises(TemporaryError):
        pick_device("cuda")


def test_a_gpu_is_never_silently_left_unused(monkeypatch):
    fake_gpu(monkeypatch, listed=("GPU 0: Test",))
    with pytest.raises(ConfigError, match="install.py"):
        pick_device()
    assert pick_device("cpu") == CPU
    fake_gpu(monkeypatch, listed=("GPU 0: Test",), build="13.2")
    with pytest.raises(TemporaryError, match="driver"):
        pick_device()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    assert pick_device() == CPU


def test_every_gpu_gets_its_own_training(make_config, tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(hardware, "usable_cores", lambda: 16)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,5")
    plan = make_plan(make_config(tmp_path), 6, tmp_path)
    assert (plan.device, plan.workers, plan.threads) == ("cuda", 2, 8)
    assert [plan.environment(s)["CUDA_VISIBLE_DEVICES"] for s in (0, 1)] == ["3", "5"]


@pytest.mark.parametrize(
    ("free_gib", "rates", "expected"),
    [
        (100, {1: 100, 2: 130, 3: 150, 4: 140}, (3, 4)),
        (100, {1: 100, 2: 103, 3: 104, 4: 90}, (1, 12)),  # not worth the memory
        (4.5, {1: 100, 2: 130, 3: 150, 4: 140}, (2, 6)),  # a third one does not fit
        (1, {1: 100}, (1, 12)),
    ],
)
def test_the_fastest_plan_that_fits_is_kept(
    make_config, tmp_path, monkeypatch, free_gib, rates, expected
):
    calls = []

    def benchmark(plan, _):
        calls.append(plan.workers)
        return rates[plan.workers], 2**30

    monkeypatch.setattr(hardware, "usable_cores", lambda: 12)
    monkeypatch.setattr(hardware, "available_memory", lambda: int(free_gib * 2**30))
    monkeypatch.setattr(hardware, "_benchmark", benchmark)
    cfg = make_config(tmp_path, "train.device=cpu")
    plan = make_plan(cfg, 6, tmp_path)
    assert (plan.workers, plan.threads) == expected
    calls.clear()
    assert make_plan(cfg, 6, tmp_path) == plan and not calls  # a resumed experiment keeps it
    if free_gib == 4.5:  # unless memory was the limit and other programs were closed
        monkeypatch.setattr(hardware, "available_memory", lambda: 100 * 2**30)
        assert make_plan(cfg, 6, tmp_path).workers == 3
    monkeypatch.setattr(hardware, "usable_cores", lambda: 6)
    make_plan(cfg, 6, tmp_path)
    assert calls  # another computer is measured again


def test_the_real_benchmark_runs(make_config, tmp_path, monkeypatch):
    monkeypatch.setattr(hardware, "_BENCHMARK_SECONDS", 0.2)
    settings = tmp_path / "settings.json"
    hardware.write_json(settings, make_config(tmp_path).model_dump(mode="json"))
    rate, peak = hardware._benchmark(Plan("cpu", 2, 1), settings)
    assert rate > 0 and 2**26 < peak < 2**34


@pytest.mark.parametrize(
    ("driver", "expected"), [("13.2", "cu132"), ("12.7", "cu126"), ("11.0", None), (None, "cpu")]
)
def test_the_installer_picks_a_build_the_driver_supports(monkeypatch, driver, expected):
    path = Path(__file__).parents[1] / "install.py"
    spec = importlib.util.spec_from_file_location("install", path)
    install = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(install)
    calls = []

    def run(command, **_):
        calls.append(" ".join(command))
        output = f"| Driver Version: 600.1   CUDA Version: {driver} |"
        return SimpleNamespace(stdout=output, returncode=int("-c" in command))

    monkeypatch.setattr(install.shutil, "which", lambda _: "nvidia-smi" if driver else None)
    monkeypatch.setattr(install.subprocess, "run", run)
    monkeypatch.setattr(install.os, "chdir", lambda _: None)
    assert install.main() == (1 if expected is None else 0)
    builds = [c.rsplit("/", 1)[1] for c in calls if "--index-url" in c]
    assert builds == ([expected] if expected and driver else [])


# --- parallel training ---------------------------------------------------------------------


@pytest.fixture
def pool(tmp_path, monkeypatch):
    """Run a script instead of the real program. ``n`` counts the starts of this run."""
    monkeypatch.setattr(parallel, "POLL_SECONDS", 0.05)

    def start(body, names=("a", "b", "c"), workers=2, stall_minutes=30):
        script = (
            "import os,sys,time,pathlib\n"
            f"d=pathlib.Path({str(tmp_path)!r})/sys.argv[-1]; c=d/'starts'\n"
            "n=int(c.read_text())+1 if c.exists() else 1; c.write_text(str(n))\n" + body
        )
        monkeypatch.setattr(parallel, "COMMAND", [sys.executable, "-c", script])
        done = []
        plan = Plan("cpu", workers, 1)
        parallel.train_in_parallel(
            list(names), tmp_path, tmp_path / "settings.json", plan, done.append, stall_minutes
        )
        starts = {n: int((tmp_path / n / "starts").read_text()) for n in names}
        return sorted(done), starts

    return start


def test_a_crashed_run_is_restarted_if_it_got_somewhere(pool):
    body = "if d.name=='b' and n<4: (d/'last.pt').write_text(str(n)); os._exit(1)"
    assert pool(body) == (["a", "b", "c"], {"a": 1, "b": 4, "c": 1})


def test_a_run_that_only_crashes_is_left_to_the_caller(pool):
    assert pool("if d.name=='b': os._exit(1)") == (["a", "c"], {"a": 1, "b": 1, "c": 1})


def test_a_hung_run_is_killed(pool):
    assert pool("if d.name=='b': time.sleep(600)", stall_minutes=0.05)[0] == ["a", "c"]


def test_an_outage_ends_all_runs_for_now(pool, monkeypatch):
    monkeypatch.setattr(parallel, "GRACE_SECONDS", 0)
    with pytest.raises(TemporaryError):
        pool("if d.name=='b': os._exit(75)\ntime.sleep(600)")


def test_memory_limits_how_many_start(monkeypatch):
    monkeypatch.setattr(parallel, "available_memory", lambda: 5)
    plan = Plan("cpu", 4, 1, worker_bytes=2)
    fresh = parallel._Worker("a", 0, None, None, frozenset(), started=parallel.time.monotonic())
    assert parallel._enough_memory(plan, [])
    assert parallel._enough_memory(plan, [fresh])
    assert not parallel._enough_memory(plan, [fresh, fresh])  # they are still growing


def test_a_run_that_fails_in_parallel_is_retried_alone(make_config, tmp_path, monkeypatch):
    cfg = make_config(
        tmp_path,
        f"experiment.directory={(tmp_path / 'x').as_posix()}",
        "experiment.seeds=[0, 1]",
        "experiment.splits=[official]",
        "experiment.bootstrap_draws=100",
        "experiment.parallel_runs=2",
        "train.max_steps=2",
    )
    monkeypatch.setattr(parallel, "COMMAND", [sys.executable, "-c", "raise SystemExit(1)"])
    limits, real = [], runner.train_in_parallel

    def spy(*arguments):
        limits.append(arguments[-1])
        real(*arguments)

    monkeypatch.setattr(runner, "train_in_parallel", spy)
    assert runner.run_experiment(cfg, stall_minutes=45).exists()
    assert limits == [45]
    assert len(list((tmp_path / "x").rglob("predictions.npz"))) == 2
    with pytest.raises(ConfigError):
        runner.run_one(with_overrides(cfg, []), "official/stacked/seed-07")
