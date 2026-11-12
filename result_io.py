"""Atomic result files; a closed display pipe must not discard completed calculations."""
import json
import os
from pathlib import Path
import sys
import tempfile


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
            temporary = f.name
            json.dump(data, f, indent=1, allow_nan=False)
            f.write("\n")
        os.replace(temporary, path)
    finally:
        if temporary and os.path.exists(temporary):
            os.unlink(temporary)


def display_safely(main):
    """Handle only a closed stdout; numerical exceptions still propagate as failures."""
    try:
        main()
        sys.stdout.flush()
    except BrokenPipeError:
        # Avoid a second exception during interpreter shutdown. Outputs are saved before print.
        with open(os.devnull, "w") as sink:
            os.dup2(sink.fileno(), sys.stdout.fileno())
