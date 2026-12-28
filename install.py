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
CUDA_BUILDS = ((13, 4), (13, 2), (13, 0), (12, 6))  # those with a version pyproject.toml accepts
ROOT = Path(__file__).parent
TORCH = re.search(r'"(torch[^"]*)"', (ROOT / "pyproject.toml").read_text(encoding="utf-8"))[1]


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


def torch_is_ready() -> bool:
    """Whether the installed PyTorch can use the GPU and has a version this project accepts.

    With any other version, pip would replace the GPU build with the CPU-only one.
    """
    check = (
        "import sys, torch; from pip._vendor.packaging.requirements import Requirement; "
        "accepted = Requirement(sys.argv[1]).specifier.contains(torch.__version__); "
        "sys.exit(not (accepted and torch.cuda.is_available()))"
    )
    command = [sys.executable, "-c", check, TORCH]
    return subprocess.run(command, capture_output=True).returncode == 0


def pip(*arguments: str) -> bool:
    print("pip", *arguments, flush=True)
    return subprocess.run([sys.executable, "-m", "pip", *arguments]).returncode == 0


def main() -> int:
    cuda = driver_cuda_version()
    if cuda is None:
        print("No NVIDIA GPU found: installing for the CPU.")
    elif torch_is_ready():
        print("PyTorch can already use the NVIDIA GPU.")
    else:
        print("NVIDIA GPU found; its driver supports CUDA {}.{}.".format(*cuda))
        for major, minor in CUDA_BUILDS:
            if (major, minor) <= cuda and pip(
                "install",
                "--force-reinstall",
                TORCH,
                "--index-url",
                f"{INDEX}cu{major}{minor}",
            ):
                break
        else:
            print("error: no PyTorch build for this driver. Update the NVIDIA driver.")
            return 1
    os.chdir(ROOT)  # requirements.txt refers to this folder
    if not pip("install", "-r", "requirements.txt"):
        return 1
    return subprocess.run([sys.executable, "-m", "fraud_detector.cli", "hardware"]).returncode


if __name__ == "__main__":
    sys.exit(main())
