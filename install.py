"""Install the project with the PyTorch build that fits this computer: ``python install.py``.

``pip install torch`` on Windows always installs the CPU-only build, even next to an NVIDIA GPU.
"""

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

INDEX = "https://download.pytorch.org/whl/"
CUDA_BUILDS = ((13, 2), (13, 0), (12, 8), (12, 6), (12, 4), (12, 1), (11, 8))


def driver_cuda_version() -> tuple[int, int] | None:
    """The newest CUDA version the NVIDIA driver supports, or None without an NVIDIA GPU."""
    if not (tool := shutil.which("nvidia-smi")):
        return None
    try:
        output = subprocess.run([tool], capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    found = re.search(r"CUDA Version:\s*(\d+)\.(\d+)", output)
    return (int(found[1]), int(found[2])) if found else None


def torch_works_with_gpu() -> bool:
    check = "import torch, sys; sys.exit(not torch.cuda.is_available())"
    return subprocess.run([sys.executable, "-c", check], capture_output=True).returncode == 0


def pip(*arguments: str) -> bool:
    print("pip", *arguments, flush=True)
    return subprocess.run([sys.executable, "-m", "pip", *arguments]).returncode == 0


def main() -> int:
    cuda = driver_cuda_version()
    if cuda is None:
        print("No NVIDIA GPU found: installing for the CPU.")
    elif torch_works_with_gpu():
        print("PyTorch can already use the NVIDIA GPU.")
    else:
        print("NVIDIA GPU found; its driver supports CUDA {}.{}.".format(*cuda))
        for major, minor in CUDA_BUILDS:
            if (major, minor) <= cuda and pip(
                "install",
                "--force-reinstall",
                "torch>=2.5",
                "--index-url",
                f"{INDEX}cu{major}{minor}",
            ):
                break
        else:
            print("error: no PyTorch build for this driver. Update the NVIDIA driver.")
            return 1
    os.chdir(Path(__file__).parent)  # requirements.txt refers to this folder
    if not pip("install", "-r", "requirements.txt"):
        return 1
    return subprocess.run([sys.executable, "-m", "fraud_detector.cli", "hardware"]).returncode


if __name__ == "__main__":
    sys.exit(main())
