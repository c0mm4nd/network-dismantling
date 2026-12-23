"""Read benchmark inputs pinned by SHA-256."""

from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen


def load(
    cache: Path,
    name: str,
    url: str,
    digest: str,
    *,
    timeout: int = 90,
    error: str | None = None,
) -> bytes:
    """Verify cached files on every read and downloads before saving."""
    path = cache / name
    cached = path.exists()
    if cached:
        data = path.read_bytes()
    else:
        with urlopen(url, timeout=timeout) as response:
            data = response.read()
    if sha256(data).hexdigest() != digest:
        raise ValueError(error or f"Invalid file {name}")
    if not cached:
        cache.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return data
