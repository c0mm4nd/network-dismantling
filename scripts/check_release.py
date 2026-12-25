"""Validate the release event before any distribution can be published."""

import json
import os
import re
from pathlib import Path


def check_release(version: str, tag: str, *, prerelease: bool) -> None:
    """Require a canonical stable version or a numbered opt-in beta."""
    number = r"(?:0|[1-9][0-9]*)"
    pattern = rf"v{number}\.{number}\.{number}"
    if prerelease:
        pattern += r"b[1-9][0-9]*"
    if tag != f"v{version}" or not re.fullmatch(pattern, tag):
        expected = "beta vX.Y.ZbN" if prerelease else "stable vX.Y.Z"
        raise ValueError(f"Expected a {expected} tag matching {version}, got {tag}")


if __name__ == "__main__":
    import tomllib

    release = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())["release"]
    version = tomllib.loads(Path("pyproject.toml").read_text())["project"]["version"]
    check_release(
        version, os.environ["GITHUB_REF_NAME"], prerelease=release["prerelease"]
    )
