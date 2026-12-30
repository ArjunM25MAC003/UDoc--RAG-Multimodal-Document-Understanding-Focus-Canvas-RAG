"""Checkpoint helpers shared by UDoc++ training stages."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any


def checkpoint_signature(settings: dict[str, Any]) -> str:
    payload = json.dumps(settings, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def is_completed_checkpoint(
    checkpoint: Any, signature: str, required_epochs: int
) -> bool:
    """Return whether a final model matches this run and covers its epoch target."""
    if not isinstance(checkpoint, dict):
        return False
    if not isinstance(checkpoint.get("state_dict"), dict):
        return False
    if checkpoint.get("training_signature") != signature:
        return False
    try:
        return int(checkpoint.get("completed_epochs", 0)) >= required_epochs
    except (TypeError, ValueError):
        return False


def capture_rng_state() -> dict[str, Any]:
    """Capture random generator states so mid-epoch training can resume exactly."""
    import random

    import numpy as np
    import torch

    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def restore_rng_state(state: dict[str, Any]) -> None:
    """Restore states returned by :func:`capture_rng_state`."""
    import random

    import numpy as np
    import torch

    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([rng_state.cpu() for rng_state in state["cuda"]])


def atomic_torch_save(payload: Any, path: str | Path) -> None:
    """Write a torch checkpoint atomically beside its final destination."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    os.close(fd)
    try:
        import torch

        torch.save(payload, temporary_name)
        os.replace(temporary_name, destination)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def load_compatible_checkpoint(path: str | Path, signature: str, *, map_location: Any):
    """Load a checkpoint only when its data/model configuration matches."""
    import torch

    try:
        checkpoint = torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:  # PyTorch versions before weights_only was introduced.
        checkpoint = torch.load(path, map_location=map_location)
    actual = checkpoint.get("signature") if isinstance(checkpoint, dict) else None
    if actual != signature:
        raise ValueError(
            f"Checkpoint at {path} is incompatible with this run. Delete or move it, "
            "or restore the matching model, dataset, and sample settings."
        )
    return checkpoint


def atomic_pickle_dump(payload: Any, path: str | Path) -> None:
    """Write a trusted local cache atomically beside its destination."""
    import pickle

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    os.close(fd)
    try:
        with open(temporary_name, "wb") as stream:
            pickle.dump(payload, stream, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(temporary_name, destination)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def atomic_write_text(content: str, path: str | Path) -> None:
    """Replace a text file atomically, keeping the temporary file on the same disk."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as stream:
            stream.write(content)
        os.replace(temporary_name, destination)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise

def load_pickle(path: str | Path):
    import pickle

    with Path(path).open("rb") as stream:
        return pickle.load(stream)
