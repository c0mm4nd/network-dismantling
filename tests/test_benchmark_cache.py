from hashlib import sha256
from io import BytesIO

import pytest

from benchmarks import cache


def test_download_once_and_recheck_cached_bytes(tmp_path, monkeypatch):
    payload = b"benchmark fixture"
    digest = sha256(payload).hexdigest()
    calls = []

    def download(url, timeout):
        calls.append((url, timeout))
        return BytesIO(payload)

    monkeypatch.setattr(cache, "urlopen", download)
    root = tmp_path / "cache"
    args = root, "fixture", "https://example.org/fixture", digest
    assert cache.load(*args, timeout=60) == payload
    assert cache.load(*args) == payload
    path = root / "fixture"
    path.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Invalid file fixture"):
        cache.load(*args)
    assert path.read_bytes() == b"corrupt"
    assert calls == [(args[2], 60)]


def test_reject_bad_download_before_writing(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "urlopen", lambda url, timeout: BytesIO(b"wrong"))
    with pytest.raises(ValueError, match="checkpoint mismatch"):
        cache.load(
            tmp_path,
            "model",
            "https://example.org/model",
            sha256(b"expected").hexdigest(),
            error="checkpoint mismatch",
        )
    assert not (tmp_path / "model").exists()
