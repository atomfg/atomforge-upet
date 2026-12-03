"""Host-side tests of the checkpoint cache, against a local file URL."""

import hashlib

import pytest

from atomforge_upet import cache


@pytest.fixture(autouse=True)
def cache_dir(tmp_path, monkeypatch):
    monkeypatch.setenv(cache.CACHE_DIR_ENV, str(tmp_path / "cache"))
    return tmp_path / "cache"


@pytest.fixture
def source(tmp_path):
    path = tmp_path / "source.ckpt"
    path.write_bytes(b"checkpoint bytes")
    return path, hashlib.sha256(b"checkpoint bytes").hexdigest()


def test_fetch_downloads_and_keeps_the_name(source, cache_dir):
    path, sha256 = source
    fetched = cache.fetch_checkpoint(path.as_uri(), sha256, "pet-x-s-v1.0.0.ckpt")
    assert fetched == cache_dir / "checkpoints" / sha256 / "pet-x-s-v1.0.0.ckpt"
    assert fetched.read_bytes() == b"checkpoint bytes"


def test_fetch_reuses_the_cached_file(source):
    path, sha256 = source
    first = cache.fetch_checkpoint(path.as_uri(), sha256, "a.ckpt")
    path.unlink()
    assert cache.fetch_checkpoint(path.as_uri(), sha256, "a.ckpt") == first


def test_hash_mismatch_is_an_error_and_leaves_nothing(source, cache_dir):
    path, _ = source
    wrong = "0" * 64
    with pytest.raises(ValueError, match="not the pinned"):
        cache.fetch_checkpoint(path.as_uri(), wrong, "a.ckpt")
    directory = cache_dir / "checkpoints" / wrong
    assert not [p for p in directory.iterdir() if not p.name.endswith(".lock")]


def test_default_cache_dir(monkeypatch, tmp_path):
    monkeypatch.delenv(cache.CACHE_DIR_ENV)
    monkeypatch.setenv("HOME", str(tmp_path))
    assert cache.cache_dir() == tmp_path / ".atomforge" / "cache" / "upet"
