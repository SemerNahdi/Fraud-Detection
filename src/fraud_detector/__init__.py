"""Multi-domain fraud detection: DeBERTa-v3 with a shared and per-domain LoRA adapters."""

import os

# Read when huggingface_hub is imported. Its default download client waits forever on a stalled
# connection. The plain HTTP client times out, retries and continues where it stopped.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
