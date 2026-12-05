"""The pinned checkpoint every script in this folder reads, each file checked against its size and SHA-256, and the commit
of the code pyproject.toml pins."""

import hashlib
import importlib.metadata
import json
import os

from huggingface_hub import snapshot_download

if __package__:
    from .model_pin import MODEL
else:
    from model_pin import MODEL

_installed = json.loads(importlib.metadata.distribution("haru-speech").read_text("direct_url.json"))
CODE = {"repository": _installed["url"], "commit": _installed["vcs_info"]["commit_id"]}


def check(path, size, sha256):
    """Fails unless the file at `path` has the pinned size and SHA-256."""
    actual = os.path.getsize(path)
    if actual != size:
        raise SystemExit(f"{path} has {actual} bytes, not the pinned {size}")
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            digest.update(block)
    if digest.hexdigest() != sha256:
        raise SystemExit(f"{path} has the SHA-256 {digest.hexdigest()}, not the pinned {sha256}")


def snapshot():
    """The local folder of the pinned checkpoint, downloaded and checked on first use; a folder already checked holds a
    file that says so, since hashing 10.5 GB takes a while."""
    folder = snapshot_download(MODEL["repository"], revision=MODEL["revision"], allow_patterns=list(MODEL["files"]))
    stamp = os.path.join(folder, ".pins-checked")
    if not os.path.exists(stamp):
        for name, (size, sha256) in MODEL["files"].items():
            check(os.path.join(folder, name), size, sha256)
        with open(stamp, "w") as f:
            f.write(MODEL["revision"] + "\n")
    return folder


if __name__ == "__main__":
    print(snapshot())
