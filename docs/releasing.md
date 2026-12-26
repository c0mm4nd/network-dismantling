# Publishing to PyPI

The [Publish to PyPI workflow](https://github.com/c0mm4nd/network-dismantling/actions/workflows/publish.yml) builds a source distribution and builds its wheel from that archive. It tests the installed wheel on Python 3.10, 3.11, 3.12 and 3.13 first with the core dependencies and then with the `ml` extra and CPU PyTorch. Only the publish job can request a GitHub OIDC token.

Pull requests and manual runs build and test the package without uploading to PyPI. Manual and release runs also repeat the [short SHEAR training](validation.md#shear-training-and-replay) on macOS. The Python 3.12 quality job uses constraints from `uv.lock` with CPU PyTorch. It checks the README, runs the offline tests, verifies the recorded literature comparisons and runs all 57 small-graph objectives using the pinned GDM and NIRM checkpoints. The broader [dataset replays](validation.md#running-the-checks) remain separate.

## One-time setup

In the [PyPI project publishing settings](https://pypi.org/manage/project/network-dismantling/settings/publishing/), a project owner adds a [GitHub Trusted Publisher](https://docs.pypi.org/trusted-publishers/adding-a-publisher/) with these values.

| Field | Value |
| --- | --- |
| Owner | `c0mm4nd` |
| Repository name | `network-dismantling` |
| Workflow name | `publish.yml` |
| Environment name | `pypi` |

The GitHub environment `pypi` allows deployments from tags matching `v*`. No PyPI token belongs in GitHub secrets.

## API documentation

The docs job checks the generated selector stubs, builds the HTML guide and executes its examples. The `docs` extra requires Python 3.13 for Sphinx 9.2 and Docutils 0.23. Open the [source guide](source/index.rst), download the `api-docs` artifact or run the checks in a Python 3.13 environment from the checkout.

```sh
python -m pip install ".[docs]"
python -m scripts.generate_exports --check
python -m sphinx -W -b html docs/source docs/build/html
python -m sphinx -W -b doctest docs/source docs/build/doctest
```

Check that the [PyPI project](https://pypi.org/project/network-dismantling/) points to the [current repository](https://github.com/c0mm4nd/network-dismantling) and its API guide. Verify that the downloaded guide shows the same version as the wheel.

## Release checklist

1. Choose a version that has never been uploaded to [PyPI](https://pypi.org/project/network-dismantling/#history). Update `project.version` in `pyproject.toml`, `__version__` in `network_dismantling/__init__.py`, both version strings in `docs/source/conf.py`, and the version in `CITATION.cff` and the README citation. Update `CHANGELOG.md`. Run `uv lock` and commit the changes.
2. On GitHub, select **Actions → Publish to PyPI → Run workflow** on the intended ref. Confirm all four wheel tests, the quality job and the SHEAR training job pass. Inspect `distributions` and open `index.html` in the extracted `api-docs` artifact. Manual runs never publish.
3. [Create a GitHub Release](https://github.com/c0mm4nd/network-dismantling/releases/new) at the reviewed commit. Match the tag to the package version. For a stable release use `vX.Y.Z` and leave the prerelease box unchecked. For a public PyPI beta use `vX.Y.ZbN` with a positive beta number, for example `v0.2.0b1`, and mark the GitHub release as a prerelease. Both trigger a fresh build and upload only after all checks pass. Pushing a tag alone or saving a draft does not upload to PyPI. Other tag formats and mismatched release types fail validation.
4. Confirm both files appear on PyPI and install the exact version in a clean virtual environment. If an upload fails, check the files already on PyPI before retrying. Published filenames cannot be reused.
