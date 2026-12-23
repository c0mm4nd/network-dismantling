# Publishing to PyPI

The [Publish to PyPI workflow](https://github.com/c0mm4nd/network-dismantling/actions/workflows/publish.yml) builds a source distribution and builds its wheel from that archive. It tests the installed wheel on Python 3.10 and 3.12 with CPU PyTorch. Only the publish job can request a GitHub OIDC token.

## One-time setup

In the [PyPI project publishing settings](https://pypi.org/manage/project/network-dismantling/settings/publishing/), a project owner adds a [GitHub Trusted Publisher](https://docs.pypi.org/trusted-publishers/adding-a-publisher/) with these values.

| Field | Value |
| --- | --- |
| Owner | `c0mm4nd` |
| Repository name | `network-dismantling` |
| Workflow name | `publish.yml` |
| Environment name | `pypi` |

The GitHub environment `pypi` allows deployments from tags matching `v*`. No PyPI token belongs in GitHub secrets.

## Release checklist

1. Choose a version that has never been uploaded to [PyPI](https://pypi.org/project/network-dismantling/#history). Update `project.version` in `pyproject.toml`, `__version__` in `network_dismantling/__init__.py` and both version strings in `docs/source/conf.py`. Run `uv lock` and commit the changes.
2. On GitHub, select **Actions → Publish to PyPI → Run workflow** on the intended ref. Confirm both tests pass and inspect the `distributions` artifact. Manual runs never publish.
3. [Create a GitHub Release](https://github.com/c0mm4nd/network-dismantling/releases/new) at the reviewed commit. Use a tag of the form `vX.Y.Z` matching the package version, for example `v0.1.0`. Publishing a stable release triggers a fresh build and uploads those tested artifacts. Pushing a tag alone, saving a draft or publishing a prerelease does not upload to PyPI.
4. Confirm both files appear on PyPI and install the exact version in a clean virtual environment. If an upload fails, check the files already on PyPI before retrying. Published filenames cannot be reused.
