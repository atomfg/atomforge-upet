"""The plugin's cache of pinned checkpoints.

Each checkpoint is stored under its sha256, with its upet file name (upet
reads the model name, size and version from it), and checked against the
hash after download. It is written to a temporary file and renamed into place
under a lock, so parallel workers download it once and never read a partial
file.

Pure Python apart from filelock, which is imported where it is used (the
worker has it through torch), so the logic can be tested on the host.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import urllib.request
from pathlib import Path

CACHE_DIR_ENV = "ATOMFORGE_UPET_CACHE_DIR"
_CHUNK = 1 << 20


def cache_dir() -> Path:
    """``$ATOMFORGE_UPET_CACHE_DIR``, or ``~/.atomforge/cache/upet``."""
    configured = os.environ.get(CACHE_DIR_ENV)
    if configured:
        return Path(configured).expanduser().absolute()
    return Path.home() / ".atomforge" / "cache" / "upet"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def checkpoint_path(sha256: str, filename: str) -> Path:
    return cache_dir() / "checkpoints" / sha256 / filename


def _lock(path: Path):
    from filelock import FileLock

    path.parent.mkdir(parents=True, exist_ok=True)
    return FileLock(str(path) + ".lock")


def fetch_checkpoint(url: str, sha256: str, filename: str) -> Path:
    """The checkpoint at ``url``, downloaded once into the cache and checked
    against ``sha256``. A mismatch is an error and leaves nothing behind."""
    target = checkpoint_path(sha256, filename)
    if target.exists():
        return target
    with _lock(target):
        if target.exists():
            return target
        # Same directory, so the rename is atomic.
        temporary = target.with_name(f".tmp-{os.getpid()}-{filename}")
        try:
            request = urllib.request.Request(
                url, headers={"User-Agent": "atomforge-upet"}
            )
            with (
                urllib.request.urlopen(request, timeout=600) as response,
                temporary.open("wb") as handle,
            ):
                shutil.copyfileobj(response, handle, _CHUNK)
            actual = file_sha256(temporary)
            if actual != sha256:
                raise ValueError(
                    f"the checkpoint downloaded from {url} has sha256 {actual}, "
                    f"not the pinned {sha256}"
                )
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)
    return target
