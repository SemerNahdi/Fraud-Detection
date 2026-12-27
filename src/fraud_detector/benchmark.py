"""One process of the hardware benchmark: ``python -m fraud_detector.benchmark <config> <s>``.

Runs real training steps, because synthetic matrix products rank the options differently.
"""

import json
import sys
import time
from pathlib import Path

import psutil
import torch

from .config import SHARED, load_config
from .fast import accelerate
from .hardware import prevent_slowdowns
from .model import MultiDomainFraudModel

_ROWS, _TOKENS = 4, 256


def main(config: Path, seconds: float) -> None:
    prevent_slowdowns()
    cfg = load_config(config)
    model = accelerate(MultiDomainFraudModel.create(cfg.model), torch.device("cpu"))
    model.prepare_stage(SHARED)
    model.train()
    ids = torch.randint(5, model.encoder.config.vocab_size, (_ROWS, _TOKENS))
    mask = torch.ones_like(ids)

    def step() -> None:
        output = model(ids, mask)
        (output.fraud_logits.square().sum() + output.domain_logits.square().sum()).backward()

    step()
    print("ready", flush=True)
    sys.stdin.readline()
    step()  # until all processes are under load
    steps, started = 0, time.perf_counter()
    while time.perf_counter() - started < seconds:
        step()
        steps += 1
    rate = steps * ids.numel() / (time.perf_counter() - started)
    memory = psutil.Process().memory_info()
    peak = getattr(memory, "peak_wset", None)  # Windows
    if peak is None:
        import resource

        unit = 1 if sys.platform == "darwin" else 1024
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * unit
    print(json.dumps({"rate": rate, "peak_bytes": peak}), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), float(sys.argv[2]))
