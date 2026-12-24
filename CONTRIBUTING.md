# Contributing to GeSubNet

Use Python 3.10 or later. From the repository root, install the source in editable mode and run the tests.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m unittest discover -s tests -v
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`.

## Where to make changes

| Area | Source | Tests |
| --- | --- | --- |
| Input validation and bundled cohorts | [data.py](src/gesubnet/data.py) and [datasets](src/gesubnet/datasets/) | [test_data.py](tests/test_data.py) |
| Patient-M, Graph-M and Infer-M | [models](src/gesubnet/models/) and [train.py](src/gesubnet/train.py) | [test_training.py](tests/test_training.py) |
| Checkpoints and networks | [result.py](src/gesubnet/result.py) | [test_training.py](tests/test_training.py) |
| Command line | [cli.py](src/gesubnet/cli.py) | [test_cli.py](tests/test_cli.py) |

Keep the [synthetic cohort](examples/cohort/) small enough for CPU tests. Include a minimal example and the expected result when reporting a bug. Keep patient files, checkpoints and generated outputs out of pull requests.

For changes to packaging, install a wheel in a clean environment and run the tests again. The bundled cohort test loads all four archives from the installed package.
