"""Download the recogniser (public, no account needed, about 2.3 GB).

    python tools/get_models.py models
"""
import os
import sys

from huggingface_hub import snapshot_download

REPO, REVISION, NAME = "ai-sage/GigaAM-Multilingual", "large_ctc", "ai-sage__GigaAM-Multilingual-large"
dest = os.path.join(sys.argv[1] if len(sys.argv) > 1 else "models", NAME)
snapshot_download(REPO, revision=REVISION, local_dir=dest)
size = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(dest) for f in fs)
print(f"{REPO}@{REVISION}: {size / 1e9:.2f} GB in {dest}")
