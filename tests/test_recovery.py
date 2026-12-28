"""Break things on purpose: every failure must end in the result of an undisturbed run."""

import errno
import json
import os
import random
import signal
import subprocess
import sys
import time
from pathlib import Path

import httpx2
import numpy as np
import pytest
import torch

from fraud_detector import cli, fast, files, hardware, model, network, supervisor
from fraud_detector.config import DOMAINS, SHARED, with_overrides
from fraud_detector.data import ingest
from fraud_detector.data.prepare import load_prepared, prepare_if_needed
from fraud_detector.errors import (
    AlreadyRunningError,
    DataError,
    TemporaryError,
    TrainingError,
)
from fraud_detector.evaluation import scoring
from fraud_detector.experiment import runner
from fraud_detector.training import checkpoint, loop, pipeline
from fraud_detector.training.checkpoint import load_checkpoint, read_checkpoint, save_checkpoint
from fraud_detector.training.interrupt import StopRequested

SRC = str(Path(__file__).parents[1] / "src")
SMALL = ("train.shared.epochs=2", "train.domain.epochs=1", "train.max_steps=10")


def state(step, settings="s", upstream="u"):
    return {"settings": settings, "upstream": upstream, "step": step, "w": torch.arange(50)}


# --- files ---------------------------------------------------------------------------------


def test_a_failed_write_keeps_the_old_content_and_frees_the_space(tmp_path, monkeypatch):
    path = tmp_path / "a.json"
    files.write_durable(path, "old")

    def full(_):
        raise OSError(errno.ENOSPC, "disk full")

    monkeypatch.setattr(files.os, "fsync", full)
    with pytest.raises(OSError, match="disk full"):
        files.write_durable(path, "new")
    assert path.read_text() == "old"
    assert [p.name for p in tmp_path.iterdir()] == ["a.json"]


def test_a_briefly_locked_file_is_retried(tmp_path, monkeypatch):
    real, calls = os.replace, []

    def flaky(a, b):
        calls.append(a)
        if len(calls) < 3:
            raise PermissionError("in use")
        real(a, b)

    monkeypatch.setattr(files.os, "replace", flaky)
    files.write_durable(tmp_path / "a", "x")
    assert (tmp_path / "a").read_text() == "x"


def test_directory_swap_can_be_cut_off_anywhere(tmp_path, monkeypatch):
    target, staging = tmp_path / "bundle", tmp_path / "bundle.tmp"
    for directory, text in ((target, "old"), (staging, "new")):
        directory.mkdir()
        (directory / "f").write_text(text)
    real, calls = files.replace, []

    def dies_between_renames(a, b):
        calls.append(a)
        if len(calls) == 2:
            raise KeyboardInterrupt
        real(a, b)

    monkeypatch.setattr(files, "replace", dies_between_renames)
    with pytest.raises(KeyboardInterrupt):
        files.swap_directory(staging, target)
    monkeypatch.setattr(files, "replace", real)
    files.recover_directory(target)
    assert (target / "f").read_text() == "old"
    files.swap_directory(staging, target)
    assert (target / "f").read_text() == "new"
    assert [p.name for p in tmp_path.iterdir()] == ["bundle"]


def test_second_process_is_refused_until_the_first_dies(tmp_path, monkeypatch):
    monkeypatch.setattr(files, "_LOCK_WAIT_SECONDS", 0)
    lock = tmp_path / "x.lock"
    code = (
        "import sys,time; from pathlib import Path; from fraud_detector.files import *\n"
        "with exclusive_lock(Path(sys.argv[1])): print('held', flush=True); time.sleep(60)"
    )
    child = subprocess.Popen(
        [sys.executable, "-c", code, str(lock)],
        stdout=subprocess.PIPE,
        env={**os.environ, "PYTHONPATH": SRC},
    )
    try:
        assert child.stdout.readline().strip() == b"held"
        with pytest.raises(AlreadyRunningError), files.exclusive_lock(lock):
            pass
    finally:
        child.kill()
        child.wait()
    monkeypatch.setattr(files, "_LOCK_WAIT_SECONDS", 10)
    with files.exclusive_lock(lock):
        pass


# --- checkpoints ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "damage",
    [
        lambda b: b"",
        lambda b: b[: len(b) // 2],
        lambda b: bytes(len(b)),
        lambda b: b[:-200] + bytes([b[-200] ^ 1]) + b[-199:],
    ],
    ids=["empty", "cut off", "zeros", "one flipped bit"],
)
def test_damaged_checkpoint_falls_back_to_the_previous_one(tmp_path, damage):
    path = tmp_path / "last.pt"
    save_checkpoint(path, state(1))
    save_checkpoint(path, state(2))
    path.write_bytes(damage(path.read_bytes()))
    assert load_checkpoint(path, "s", "u")["step"] == 1
    assert (tmp_path / "last.pt.damaged").exists()
    checkpoint.previous(path).write_bytes(b"")
    assert load_checkpoint(path, "s", "u") is None


@pytest.mark.parametrize("survived", range(4))
def test_save_can_be_cut_off_at_every_rename(tmp_path, monkeypatch, survived):
    """Three renames happen: temporary -> new, current -> previous, new -> current."""
    path = tmp_path / "last.pt"
    save_checkpoint(path, state(1))
    save_checkpoint(path, state(2))
    real, calls = os.replace, []

    def dies(a, b):
        if len(calls) == survived:
            raise KeyboardInterrupt
        calls.append(a)
        real(a, b)

    monkeypatch.setattr(files.os, "replace", dies)
    try:
        save_checkpoint(path, state(3))
    except KeyboardInterrupt:
        pass
    monkeypatch.setattr(files.os, "replace", real)
    assert load_checkpoint(path, "s", "u")["step"] == (2 if survived == 0 else 3)
    save_checkpoint(path, state(4))
    assert load_checkpoint(path, "s", "u")["step"] == 4


def test_other_settings_are_refused_but_outdated_weights_are_redone(tmp_path):
    path = tmp_path / "last.pt"
    save_checkpoint(path, state(1))
    with pytest.raises(TrainingError, match="--restart"):
        load_checkpoint(path, "other", "u")
    assert load_checkpoint(path, "s", "other") is None


# --- training ------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def reference(make_config, tmp_path_factory):
    cfg = make_config(tmp_path_factory.mktemp("reference"), *SMALL)
    pipeline.train(cfg)
    return cfg


def assert_same_weights(a, b):
    for variant in (SHARED, *DOMAINS):
        x, y = (read_checkpoint(c.paths.checkpoint_dir / variant / "last.pt") for c in (a, b))
        assert x["progress"] == y["progress"]
        for part in ("model", "best"):
            assert all(torch.equal(x[part][k], y[part][k]) for k in x[part]), variant


def test_stop_signal_saves_the_current_step_and_resumes_exactly(
    reference, make_config, tmp_path, monkeypatch
):
    cfg = make_config(tmp_path, *SMALL)
    real, steps = loop.heartbeat, []

    def stop_at_step_3():
        steps.append(1)
        if len(steps) == 3:
            signal.raise_signal(signal.SIGINT)
        real()

    monkeypatch.setattr(loop, "heartbeat", stop_at_step_3)
    with pytest.raises(StopRequested):
        pipeline.train(cfg)
    saved = read_checkpoint(cfg.paths.checkpoint_dir / SHARED / "last.pt")
    assert saved["progress"]["step"] == 3  # between two evaluations: no step was lost
    monkeypatch.setattr(loop, "heartbeat", real)
    pipeline.train(cfg)
    assert_same_weights(reference, cfg)


def test_a_stop_during_an_evaluation_keeps_the_steps_before_it(
    reference, make_config, tmp_path, monkeypatch
):
    cfg = make_config(tmp_path, *SMALL, "train.checkpoint_minutes=9", "train.eval_batch_tokens=512")
    real = scoring.heartbeat

    def stop():
        signal.raise_signal(signal.SIGINT)

    monkeypatch.setattr(scoring, "heartbeat", stop)
    with pytest.raises(StopRequested):
        pipeline.train(cfg)
    saved = read_checkpoint(cfg.paths.checkpoint_dir / SHARED / "last.pt")["progress"]
    assert saved["step"] > 0 and saved["evaluation_due"]
    monkeypatch.setattr(scoring, "heartbeat", real)
    pipeline.train(cfg)
    assert_same_weights(reference, cfg)


def test_checkpoint_frequency_and_memory_settings_may_change_midway(reference):
    changed = with_overrides(
        reference,
        ["train.max_batch_tokens=512", "train.checkpoint_minutes=9", "train.device=cpu"],
    )
    pipeline.train(changed)  # everything is finished, so this only has to be accepted


def test_a_full_disk_does_not_end_training(reference, make_config, tmp_path, monkeypatch):
    cfg = make_config(tmp_path, *SMALL, "train.checkpoint_minutes=0")
    real, calls = loop.save_checkpoint, []

    def full_for_a_while(path, state):
        calls.append(path)
        if 2 <= len(calls) <= 6:
            raise OSError(errno.ENOSPC, "disk full")
        real(path, state)

    monkeypatch.setattr(loop, "save_checkpoint", full_for_a_while)
    pipeline.train(cfg)
    assert_same_weights(reference, cfg)


@pytest.mark.parametrize(
    "error",
    [
        torch.OutOfMemoryError("CUDA out of memory"),
        RuntimeError("DefaultCPUAllocator: not enough memory: you tried to allocate 9 bytes."),
    ],
    ids=["gpu", "cpu"],
)
def test_running_out_of_memory_splits_the_batch(make_config, tmp_path, monkeypatch, error):
    monkeypatch.setattr(fast._FastDropout, "forward", lambda self, x: x)
    real, largest = loop.multitask_loss, []

    def limited(output, part, *rest):
        if len(part["labels"]) > 5:
            raise error
        largest.append(len(part["labels"]))
        return real(output, part, *rest)

    plain, tight = (make_config(tmp_path / n, "train.max_steps=1") for n in ("plain", "tight"))
    pipeline.train(plain)
    monkeypatch.setattr(loop, "multitask_loss", limited)
    pipeline.train(tight)
    a, b = (read_checkpoint(c.paths.checkpoint_dir / SHARED / "last.pt") for c in (plain, tight))
    assert b["progress"]["halvings"] == 2 and max(largest) == 4
    # One step moves a weight by 0.01. Where the gradient is almost zero, Adam magnifies rounding.
    assert all(torch.allclose(a["model"][k], b["model"][k], atol=1e-4) for k in a["model"])


def test_evaluation_survives_running_out_of_memory(reference, monkeypatch):
    normal = pipeline.evaluate(reference)
    real = pipeline.MultiDomainFraudModel.forward

    def limited(self, input_ids, attention_mask):
        if len(input_ids) > 7:
            raise torch.OutOfMemoryError("CUDA out of memory")
        return real(self, input_ids, attention_mask)

    monkeypatch.setattr(pipeline.MultiDomainFraudModel, "forward", limited)
    split = pipeline.evaluate(reference)
    for kind in ("shared", "domain"):
        a, b = (r[kind]["calibrated"]["macro"]["f1"] for r in (normal, split))
        assert a == pytest.approx(b, abs=1e-6)


def test_a_vanished_gpu_is_reported_instead_of_using_the_cpu(make_config, tmp_path):
    cfg = make_config(tmp_path, *SMALL, f"experiment.directory={(tmp_path / 'x').as_posix()}")
    pipeline.train(cfg)
    path = cfg.paths.checkpoint_dir / SHARED / "last.pt"
    saved = read_checkpoint(path)
    save_checkpoint(path, {**saved, "device": "cuda"})
    files.write_json(tmp_path / "x" / "device.json", {"device": "cuda"})
    if torch.cuda.is_available():
        pytest.skip("needs a machine without a GPU")
    with pytest.raises(TemporaryError, match="nvidia-smi"):
        pipeline.train(cfg)
    with pytest.raises(TemporaryError, match="nvidia-smi"):
        runner.run_experiment(cfg)
    pipeline.train(with_overrides(cfg, ["train.device=cpu"]))


def test_lost_shared_stage_is_redone_with_its_domain_stages(reference, make_config, tmp_path):
    cfg = make_config(tmp_path, *SMALL)
    pipeline.train(cfg)
    for path in (cfg.paths.checkpoint_dir / SHARED).iterdir():
        path.write_bytes(b"garbage")
    pipeline.train(cfg)
    assert_same_weights(reference, cfg)


# --- data and downloads --------------------------------------------------------------------


def test_damaged_prepared_data_is_rebuilt_identically(make_config, tmp_path):
    cfg = make_config(tmp_path, f"paths.processed_dir={(tmp_path / 'p').as_posix()}")
    prepare_if_needed(cfg)
    before = load_prepared(tmp_path / "p")
    stamp = (tmp_path / "p/manifest.json").stat().st_mtime_ns
    prepare_if_needed(cfg)
    assert (tmp_path / "p/manifest.json").stat().st_mtime_ns == stamp  # reused
    for name in ("train.jsonl", "manifest.json"):
        (tmp_path / "p" / name).write_bytes(b"\0" * 100)
        prepare_if_needed(cfg)
        assert load_prepared(tmp_path / "p") == before


class ServerError(OSError):
    def __init__(self, status):
        self.response = type("Response", (), {"status_code": status})()


@pytest.fixture
def no_waiting(monkeypatch):
    waits = []
    monkeypatch.setattr(network.time, "sleep", waits.append)
    return waits


@pytest.mark.parametrize(
    "error",
    [ConnectionError("gone"), TimeoutError(), ServerError(503), httpx2.ReadTimeout("slow")],
)
def test_connection_problems_are_waited_out(no_waiting, error):
    outcomes = [error, error, "done"]

    def fetch():
        result = outcomes.pop(0)
        if isinstance(result, Exception):
            raise OSError("cannot load") from result
        return result

    assert network.with_retries(fetch, "x") == "done"
    assert len(no_waiting) == 2


def test_only_connection_problems_are_retried(no_waiting):
    def missing():
        raise ServerError(404)

    with pytest.raises(ServerError):
        network.with_retries(missing, "x")
    assert not no_waiting

    def offline():
        raise ConnectionError

    with pytest.raises(TemporaryError):
        network.with_retries(offline, "x")


def test_a_slow_download_does_not_look_hung(monkeypatch):
    beats = []
    monkeypatch.setattr(network, "heartbeat", lambda: beats.append(1))
    monkeypatch.setattr(network, "_BEAT_SECONDS", 0.01)
    with network._alive():
        time.sleep(0.2)
    assert beats


def test_a_damaged_backbone_is_fetched_again():
    calls = []

    class Loader:
        @staticmethod
        def from_pretrained(_, **options):
            calls.append(options)
            if not options.get("force_download"):
                raise RuntimeError("the file is damaged")
            return "model"

    assert model._load(Loader, "microsoft/deberta-v3-small", None) == "model"
    assert [set(c) - {"revision"} for c in calls] == [
        {"local_files_only"},
        set(),
        {"force_download"},
    ]
    assert len(calls[0]["revision"]) == 40  # an exact commit, not a moving branch


def test_interrupted_download_is_not_trusted(tmp_path, raw_dir, monkeypatch, no_waiting):
    import huggingface_hub

    forced = []

    def fake(*_, local_dir, force_download, **__):
        forced.append(force_download)
        for source in raw_dir.rglob("*.jsonl"):
            target = local_dir / source.relative_to(raw_dir)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(source.read_bytes())
            if len(forced) == 1:
                raise KeyboardInterrupt  # power cut after the first file

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake)
    settings, target = pipeline.Config().data, tmp_path / "raw"
    with pytest.raises(KeyboardInterrupt):
        ingest.ensure_raw(settings, target)
    with pytest.raises(DataError, match="did not finish"):
        ingest.load_raw(target)
    ingest.ensure_raw(settings, target)
    ingest.ensure_raw(settings, target)  # complete: no third download
    assert forced == [False, True]
    assert ingest.load_raw(target)


# --- supervisor ----------------------------------------------------------------------------


@pytest.fixture
def fake_child(tmp_path, monkeypatch):
    """Run a script instead of the real program. ``n`` counts its starts."""
    monkeypatch.setattr(supervisor, "POLL_SECONDS", 0.05)
    monkeypatch.setattr(supervisor, "_BACKOFF_SECONDS", (0.01,))
    # supervise() would replace the handlers of the test run itself.
    monkeypatch.setattr(supervisor.signal, "signal", lambda *_: None)

    def run(body, stall_minutes=1.0):
        script = (
            "import os,sys,time,pathlib\n"
            f"d=pathlib.Path({str(tmp_path)!r}); c=d/'starts'\n"
            "n=int(c.read_text())+1 if c.exists() else 1; c.write_text(str(n))\n" + body
        )
        monkeypatch.setattr(supervisor, "COMMAND", [sys.executable, "-c", script])
        code = supervisor.supervise([], tmp_path, stall_minutes)
        return code, int((tmp_path / "starts").read_text())

    return run


def test_only_an_unbroken_silence_counts_as_a_stall(tmp_path):
    beat = tmp_path / "heartbeat"
    beat.touch()
    watch = supervisor.StallWatch(beat, polls=2)
    assert [watch.stalled() for _ in range(2)] == [False, False]
    os.utime(beat, (1, 1))
    assert [watch.stalled() for _ in range(3)] == [False, False, True]
    beat.unlink()  # a missing file is silence as well
    assert watch.stalled()


def test_supervisor_restarts_after_crashes_and_hard_kills(fake_child, tmp_path):
    code, starts = fake_child("print('try', n)\nif n < 4: os._exit([1, 137, 75][n - 1])")
    assert (code, starts) == (0, 4)
    assert "try 4" in (tmp_path / "log.jsonl").read_text()


def test_supervisor_replaces_a_hung_process(fake_child):
    assert fake_child("if n == 1: time.sleep(600)", stall_minutes=0.02) == (0, 2)


@pytest.mark.parametrize("code", [2, 130])
def test_supervisor_does_not_repeat_what_cannot_help(fake_child, code):
    assert fake_child(f"sys.exit({code})") == (code, 1)


def test_supervisor_gives_up_only_without_progress(fake_child, tmp_path):
    progress = "(d/'last.pt').write_text(str(n))\nif n < 12: os._exit(1)"
    assert fake_child(progress) == (0, 12)
    (tmp_path / "starts").unlink()
    with pytest.raises(TrainingError, match="without progress"):
        fake_child("os._exit(1)")
    assert (tmp_path / "starts").read_text() == "6"


@pytest.mark.parametrize("replaced", [False, True], ids=["killed", "killed and restarted"])
def test_a_worker_ends_with_its_supervisor(tmp_path, replaced):
    """Even one that hangs and ignores the request to stop."""
    code = (
        "import time\nfrom fraud_detector import supervisor as s\n"
        "s.GRACE_SECONDS = 0.5\ns.follow_parent()\nprint('up', flush=True)\n"
        "while True:\n  try: time.sleep(0.1)\n"
        "  except KeyboardInterrupt: print('asked', flush=True)"
    )
    lock = tmp_path / supervisor._LOCK_NAME
    env = {
        **os.environ,
        "PYTHONPATH": SRC,
        supervisor.OWNER_VARIABLE: files.set_owner(lock),
    }
    with files.exclusive_lock(lock):
        child = subprocess.Popen([sys.executable, "-c", code], env=env, stdout=subprocess.PIPE)
        try:
            assert child.stdout.readline().strip() == b"up"
            time.sleep(2.5)
            assert child.poll() is None
            if replaced:  # the new supervisor holds the lock from now on
                files.set_owner(lock)
                output, _ = child.communicate(timeout=20)
        except BaseException:
            child.kill()
            raise
    if not replaced:
        try:
            output, _ = child.communicate(timeout=20)
        finally:
            child.kill()
    assert output.strip() == b"asked" and child.returncode == supervisor.EXIT_STOPPED


def test_outages_are_waited_out_without_limit(fake_child):
    assert fake_child("if n < 12: os._exit(75)") == (0, 12)


def test_outages_do_not_count_as_crashes(fake_child):
    assert fake_child("if n < 9: os._exit(1 if n > 5 else 75)") == (0, 9)


def test_the_stall_limit_reaches_the_experiment(tmp_path, monkeypatch):
    """Its parallel trainings are watched by the experiment, not by the supervisor."""
    started, received = [], []
    monkeypatch.setattr(cli, "supervise", lambda arguments, *_: started.append(arguments) or 0)
    directory = f"experiment.directory={tmp_path.as_posix()}"
    assert cli.main(["--set", directory, "run", "--stall-minutes", "45"]) == 0
    monkeypatch.setattr(
        runner, "run_experiment", lambda *_, **options: received.append(options["stall_minutes"])
    )
    monkeypatch.setattr(hardware, "prevent_slowdowns", lambda: None)
    assert cli.main(started[0]) == 0
    assert received == [45]


# --- everything together -------------------------------------------------------------------


@pytest.mark.parametrize("parallel", [1, 2], ids=["one at a time", "in parallel"])
def test_repeatedly_killed_experiment_gives_identical_results(make_config, tmp_path, parallel):
    """The real command, killed without warning at random moments, with files damaged as well."""
    settings = (
        *SMALL,
        "train.checkpoint_minutes=0",
        f"experiment.seeds={list(range(parallel))}",
        f"experiment.parallel_runs={parallel}",
        "experiment.splits=[official]",
        "train.threads=1",  # sharing the cores differently would change the rounding
        "experiment.bootstrap_draws=100",
    )
    calm, rough = (
        make_config(
            tmp_path,
            *settings,
            f"experiment.directory={(tmp_path / n).as_posix()}",
        )
        for n in ("calm", "rough")
    )
    config_file = tmp_path / "rough.yaml"
    config_file.write_text(json.dumps(rough.model_dump(mode="json")))
    runner.run_experiment(with_overrides(calm, ["experiment.parallel_runs=1"]))

    rng = random.Random(0)
    command = [sys.executable, "-m", "fraud_detector.cli", "--config", str(config_file)]
    env = {**os.environ, "PYTHONPATH": SRC}
    run, log = tmp_path / "rough/official/stacked/seed-0", tmp_path / "output.txt"
    for kills in range(6):
        seen = supervisor.progress(tmp_path / "rough")
        with log.open("wb") as output:  # a pipe would fill up and block the child
            child = subprocess.Popen(
                [*command, "experiment"], env=env, stdout=output, stderr=output
            )
        try:
            if kills == 5:
                assert child.wait(timeout=200) == 0, log.read_text()[-3000:]
                break
            # Kill only after some progress, at a random moment, so that the test ends.
            deadline = time.monotonic() + 100
            while supervisor.progress(tmp_path / "rough") == seen:
                assert child.poll() is None and time.monotonic() < deadline, log.read_text()[-3000:]
                time.sleep(0.02)
            time.sleep(rng.uniform(0, 0.6))
            assert child.poll() is None, "finished before it could be killed"
        finally:
            child.kill()
            child.wait()
        written = sorted(run.rglob("last.pt"), key=lambda p: p.stat().st_mtime_ns)
        if kills % 2 and written:  # and the newest file did not survive the power cut
            written[-1].write_bytes(written[-1].read_bytes()[:1000])
    for seed in range(parallel):
        name = f"official/stacked/seed-{seed}/predictions.npz"
        with np.load(tmp_path / "calm" / name) as a, np.load(tmp_path / "rough" / name) as b:
            assert all(np.array_equal(a[k], b[k]) for k in a.files)
    assert ("parallel_started" in log.read_text()) == (parallel > 1)

    # A finished run whose results are damaged is scored again, not trained again.
    expected = (tmp_path / "calm/results.md").read_text(encoding="utf-8")
    (run / "predictions.npz").write_bytes(b"damaged")
    (run / "metrics.json").write_bytes(b"")
    (run / "run.json").write_bytes(b"\0\0\0")
    (tmp_path / "rough/official/baseline.npz").write_bytes(b"PK")
    report = runner.run_experiment(rough)
    assert report.read_text(encoding="utf-8").replace("rough", "calm") == expected
