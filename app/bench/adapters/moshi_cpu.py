"""Launch moshi.run_inference without calling torch.compile.

Python 3.14 raises RuntimeError at the start of torch.compile, before
TORCHDYNAMO_DISABLE is read. This file is executed by path, so it is not a
package and sys.path[0] is the adapters directory, which does not contain moshi.
The bench interpreter is the Moshi virtualenv; moshi and torch import from there.
"""

from __future__ import annotations

import runpy
import sys
from pathlib import Path


def compile_identity(model=None, *_args, **_kwargs):
    """Stand in for torch.compile. A direct call and a decorator both return the function."""
    if callable(model):
        return model

    def decorator(fn):
        return fn

    return decorator


def main() -> None:
    # Append, do not prepend. Prepending would hide the virtualenv's moshi.
    app = Path(__file__).resolve().parents[2]
    repo = app.parent
    for entry in (str(repo), str(app)):
        if entry not in sys.path:
            sys.path.append(entry)
    import torch

    torch.compile = compile_identity
    # moshi.run_inference parses sys.argv[1:]. Drop this launcher path so the
    # flags stay the ones `python -m moshi.run_inference` received.
    sys.argv = ["moshi.run_inference", *sys.argv[1:]]
    runpy.run_module("moshi.run_inference", run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
