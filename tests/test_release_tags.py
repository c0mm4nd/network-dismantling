import pytest

from scripts.check_release import check_release


@pytest.mark.parametrize(
    "version,prerelease",
    [("0.1.0", False), ("0.2.0b1", True), ("10.2.3b12", True)],
)
def test_matching_release(version, prerelease):
    check_release(version, "v" + version, prerelease=prerelease)
    with pytest.raises(ValueError):
        check_release(version, "v" + version, prerelease=not prerelease)


@pytest.mark.parametrize(
    "version,tag",
    [
        ("0.2.0b1", "v0.2.0b2"),
        ("0.2.0b1", "0.2.0b1"),
        ("0.2.0b0", "v0.2.0b0"),
        ("0.2.0b01", "v0.2.0b01"),
        ("0.2.0.dev0", "v0.2.0.dev0"),
        ("0.2.0rc1", "v0.2.0rc1"),
        ("0.2.0", "v0.2.1"),
    ],
)
def test_mismatched_or_unsupported_release(version, tag):
    for prerelease in (False, True):
        with pytest.raises(ValueError):
            check_release(version, tag, prerelease=prerelease)
