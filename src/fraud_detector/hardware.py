"""Find out what this computer has and use all of it.

NVIDIA GPUs are used when there are any. On a CPU the best split of the cores between trainings
that run side by side cannot be derived from a data sheet, so it is measured.
"""

import ctypes
import gc
import json
import os
import platform
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import psutil
import torch

from .config import Config
from .errors import ConfigError, FraudDetectorError, TemporaryError
from .files import read_json, write_json
from .logs import EventLogger, heartbeat

log = EventLogger("hardware")

# Small passes stay in the CPU's caches: 1,024 tokens trained faster than 2,048 or 4,096.
_TRAIN_TOKENS = {"cuda": 4096, "cpu": 1024}
_EVAL_TOKENS = {"cuda": 16384, "cpu": 4096}
_MIN_GAIN = 1.05  # what one more training at a time must bring to be worth its memory
_BENCHMARK_SECONDS = 8
_GIB = 1024**3
_RESERVED_BYTES = _GIB * 3 // 4  # left to the system and other programs
# What a real training needs on top of the benchmark's peak: 0.33 GiB on the full dataset.
_EXTRA_BYTES = _GIB * 2 // 5


# --- device --------------------------------------------------------------------------------


@lru_cache
def nvidia_gpus() -> tuple[str, ...]:
    """The NVIDIA GPUs the driver reports, whether or not PyTorch can use them."""
    if not (tool := shutil.which("nvidia-smi")):
        return ()
    try:
        result = subprocess.run([tool, "-L"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return ()
    return tuple(line for line in result.stdout.splitlines() if line.startswith("GPU "))


def pick_device(requested: str = "auto") -> torch.device:
    """The GPU if there is one, otherwise the CPU.

    A GPU that is present but unusable is an error: silently training for days on the CPU next to
    an idle GPU is never what the user wants.
    """
    if requested == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    hidden = os.environ.get("CUDA_VISIBLE_DEVICES", "0").strip() in ("", "-1")
    if not hidden and (gpus := nvidia_gpus()):
        if torch.version.cuda is None:
            raise ConfigError(
                f"This computer has a GPU ({gpus[0]}), but the installed PyTorch is the CPU-only "
                "build. Run `python install.py`, or set train.device=cpu to leave the GPU unused."
            )
        raise TemporaryError(
            f"PyTorch cannot use the GPU ({gpus[0]}). Restart the computer or update the NVIDIA "
            "driver, or set train.device=cpu to leave the GPU unused."
        )
    if requested == "cuda":
        raise TemporaryError("train.device=cuda, but no usable GPU was found")
    return torch.device("cpu")


def refuse_lost_gpu(started_on: str | None, device: str, requested: str) -> None:
    """Stop if work that began on a GPU comes back without it, instead of crawling on the CPU."""
    if started_on == "cuda" and device != "cuda" and requested == "auto":
        raise TemporaryError(
            "This run was using a GPU, but none is available now. Check the driver with "
            "nvidia-smi. To continue on the CPU anyway, set train.device=cpu."
        )


def cpu_has_bf16() -> bool:
    """Whether the CPU computes in bf16 itself. Emulating it is far slower than fp32."""
    checks = ("_is_avx512_bf16_supported", "_is_amx_tile_supported")
    return any(getattr(torch.cpu, name, bool)() for name in checks)


def with_batch_tokens(cfg: Config, device: torch.device) -> Config:
    """``cfg`` with the forward-pass sizes filled in that were left to the program."""
    chosen = {
        "max_batch_tokens": cfg.train.max_batch_tokens or _TRAIN_TOKENS[device.type],
        "eval_batch_tokens": cfg.train.eval_batch_tokens or _EVAL_TOKENS[device.type],
    }
    return cfg.model_copy(update={"train": cfg.train.model_copy(update=chosen)})


# --- processor and memory ------------------------------------------------------------------


def usable_cores() -> int:
    """Physical cores this process may use. Hyper-threads do not speed up matrix products."""
    limits = [psutil.cpu_count(logical=False) or os.cpu_count() or 1]
    if hasattr(os, "sched_getaffinity"):
        limits.append(len(os.sched_getaffinity(0)))
    try:  # the limit of a container
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        limits.append(int(quota) // int(period))
    except (OSError, ValueError):  # no container, or "max"
        pass
    return max(1, min(limits))


def available_memory() -> int:
    free = psutil.virtual_memory().available
    try:
        group = Path("/sys/fs/cgroup")
        limit = int((group / "memory.max").read_text())
        free = min(free, limit - int((group / "memory.current").read_text()))
    except (OSError, ValueError):
        pass
    return max(0, free)


def release_memory() -> None:
    """Give memory back that this process has freed but still holds.

    The process that coordinates parallel trainings loads all data first and then only waits.
    """
    gc.collect()
    try:
        if os.name == "nt":
            kernel = ctypes.WinDLL("kernel32")
            kernel.GetCurrentProcess.restype = ctypes.c_void_p
            kernel.SetProcessWorkingSetSize.argtypes = [
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_size_t,
            ]
            everything = ctypes.c_size_t(-1).value
            kernel.SetProcessWorkingSetSize(kernel.GetCurrentProcess(), everything, everything)
        elif sys.platform == "linux":
            ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass  # another C library: nothing is lost but the memory


def use_all_cores(threads: int | None = None) -> None:
    # A parallel training gets its share of the cores through this variable.
    if threads or "OMP_NUM_THREADS" not in os.environ:
        torch.set_num_threads(threads or usable_cores())


def prevent_slowdowns() -> None:
    """Windows only: no sleep while this process runs, and no power saving for it.

    Windows moves long-running programs without a visible window to the slow cores.
    """
    if os.name != "nt":
        return

    class _Throttling(ctypes.Structure):
        _fields_ = [(n, ctypes.c_ulong) for n in ("version", "control", "state")]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.SetThreadExecutionState.argtypes = [ctypes.c_uint]
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    kernel.SetProcessInformation.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_ulong,
    ]
    continuous, system_required = 0x80000000, 0x1
    awake = kernel.SetThreadExecutionState(continuous | system_required)
    process_power_throttling, execution_speed = 4, 0x1
    setting = _Throttling(1, execution_speed, 0)
    unthrottled = kernel.SetProcessInformation(
        kernel.GetCurrentProcess(),
        process_power_throttling,
        ctypes.byref(setting),
        ctypes.sizeof(setting),
    )
    if not (awake and unthrottled):
        log.warning("power_settings_unchanged", awake=bool(awake), full_speed=bool(unthrottled))


# --- plan ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class Plan:
    """How to share this computer between the trainings of an experiment."""

    device: str
    workers: int  # trainings at the same time
    threads: int  # CPU threads for each of them
    worker_bytes: int = 0  # memory each one needs; 0 if unknown

    def environment(self, slot: int) -> dict[str, str]:
        """Variables for the training in ``slot``, one of ``range(workers)``."""
        threads = str(self.threads)
        values = {name: threads for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")}
        values["RAYON_NUM_THREADS"] = threads  # the tokenizer
        if self.device == "cuda" and self.workers > 1:
            visible = os.environ.get("CUDA_VISIBLE_DEVICES")
            gpus = visible.split(",") if visible else [str(i) for i in range(self.workers)]
            values["CUDA_VISIBLE_DEVICES"] = gpus[slot].strip()
        return values


def make_plan(cfg: Config, runs: int, directory: Path) -> Plan:
    """The fastest way to train ``runs`` models here. Measured once, then kept in ``directory``.

    A resumed experiment keeps its plan, because another number of threads changes the rounding.
    Only if memory was the limit and more is free now, it is measured again.
    """
    device, cores = pick_device(cfg.train.device), usable_cores()
    if device.type == "cuda":
        workers = min(cfg.experiment.parallel_runs or torch.cuda.device_count(), runs)
        workers = min(workers, torch.cuda.device_count())
        return Plan("cuda", workers, cfg.train.threads or max(1, cores // workers))
    if (workers := cfg.experiment.parallel_runs) or runs == 1:
        workers = min(workers or 1, runs)
        return Plan("cpu", workers, cfg.train.threads or max(1, cores // workers))

    path = directory / "hardware.json"
    situation = {
        "processor": platform.processor(),
        "cores": cores,
        "memory_gib": round(psutil.virtual_memory().total / _GIB),
        "torch": torch.__version__,
        "backbone": cfg.model.backbone,
        "threads": cfg.train.threads,
        "runs": runs,
    }
    saved = read_json(path) or {}
    if saved.get("situation") == situation:
        missing = saved["bytes_for_one_more"]
        if missing is None or available_memory() < missing:
            return Plan(**saved["plan"])
    plan, measured, missing = _measure(cfg, runs, cores, directory)
    report = {
        "situation": situation,
        "plan": asdict(plan),
        "tokens_per_second": measured,
        "bytes_for_one_more": missing,
    }
    write_json(path, report)
    return plan


def _measure(
    cfg: Config, runs: int, cores: int, directory: Path
) -> tuple[Plan, dict[str, int], int | None]:
    """The plan, tokens per second per option, and the memory that would allow another option."""
    settings = directory / "benchmark-settings.json"
    write_json(settings, cfg.model_dump(mode="json"))
    best, best_rate, measured, memory = None, 0.0, {}, available_memory()
    missing = None
    try:
        for workers in (1, 2, 3, 4, 6, 8, 12, 16, 24, 32):
            threads = cfg.train.threads or max(1, cores // workers)
            if workers > min(runs, cores):
                break
            if best and (needed := workers * best.worker_bytes + _RESERVED_BYTES) > memory:
                missing = needed
                log.warning(
                    "memory_limits_parallel_trainings",
                    parallel=best.workers,
                    free_gib=round(memory / _GIB, 1),
                    needed_gib_for_more=round(needed / _GIB, 1),
                    hint="close other programs and start again",
                )
                break
            plan = Plan("cpu", workers, threads)
            try:
                rate, peak = _benchmark(plan, settings)
            except FraudDetectorError as exc:
                log.warning("benchmark_failed", workers=workers, error=str(exc))
                break
            measured[f"{workers} x {threads} threads"] = round(rate)
            log.info("benchmark", workers=workers, threads=threads, tokens_per_second=round(rate))
            if best is None or rate > _MIN_GAIN * best_rate:
                needed = max(peak + _EXTRA_BYTES, best.worker_bytes if best else 0)
                best, best_rate = Plan("cpu", workers, threads, needed), rate
            elif rate < best_rate:
                break  # the cores are saturated
    finally:
        settings.unlink(missing_ok=True)
    return best or Plan("cpu", 1, cfg.train.threads or cores), measured, missing


def _benchmark(plan: Plan, settings: Path) -> tuple[float, int]:
    """Real training steps in ``plan.workers`` processes at once: total tokens/s, peak bytes."""
    command = [sys.executable, "-m", "fraud_detector.benchmark", str(settings)]
    command.append(str(_BENCHMARK_SECONDS))
    children = []
    try:
        for slot in range(plan.workers):
            children.append(
                subprocess.Popen(
                    command,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    text=True,
                    env={**os.environ, **plan.environment(slot)},
                )
            )
        for child in children:  # all have loaded their model
            if child.stdout.readline().strip() != "ready":
                raise FraudDetectorError("a benchmark process ended early")
            heartbeat()
        for child in children:
            child.stdin.write("go\n")
            child.stdin.flush()
        results = [json.loads(child.communicate(timeout=300)[0]) for child in children]
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        raise FraudDetectorError(f"the benchmark failed: {exc}") from exc
    finally:
        for child in children:
            if child.poll() is None:
                child.kill()
            child.wait()
            child.stdout.close()
            child.stdin.close()
    heartbeat()
    return sum(r["rate"] for r in results), max(r["peak_bytes"] for r in results)


def describe() -> dict:
    """What was found, for the ``hardware`` command."""
    try:
        device = pick_device().type
    except FraudDetectorError as exc:
        device = f"none usable: {exc}"
    return {
        "processor": platform.processor(),
        "physical_cores": usable_cores(),
        "instructions": torch.backends.cpu.get_cpu_capability(),
        "bf16_on_cpu": cpu_has_bf16(),
        "memory_gib": round(psutil.virtual_memory().total / _GIB, 1),
        "available_memory_gib": round(available_memory() / _GIB, 1),
        "nvidia_gpus": list(nvidia_gpus()),
        "torch": torch.__version__,
        "training_device": device,
    }
