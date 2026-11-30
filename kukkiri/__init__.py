
import os

_windows_driver = os.name == "nt" or "microsoft" in os.uname().release.lower()
if not _windows_driver and not (os.environ.get("PYTORCH_CUDA_ALLOC_CONF") or os.environ.get("PYTORCH_ALLOC_CONF")):
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "garbage_collection_threshold:0.7"

__version__ = "0.0.0.dev0"
