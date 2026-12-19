# Caketool — AGENTS.md

Guidance for AI coding agents and human contributors working in this repo.

caketool is an opinionated orchestration and abstraction layer over the machine learning
lifecycle: config → data checks → split → train → evaluate → track → register → serve →
monitor. It does not reimplement heavy systems (MLflow, Optuna, FastAPI); it wraps them
behind small interfaces and runs locally with no server. Version 2.0 is a full rewrite;
1.x is no longer maintained.

Supports Python 3.10–3.12. Published to [PyPI](https://pypi.org/project/caketool/); docs
(blog + API reference) at <https://mazino2d.github.io/caketool>.

## Language policy

Write everything in English: code, comments, docstrings, docs, notebooks, commit messages
and PR descriptions.

## Design principles

1. **Light core, heavy extras.** The core install stays small (numpy, pandas,
   scikit-learn, scipy, pydantic, pyyaml, joblib, typer). Any other framework or service
   goes behind an optional extra:
   - declare it in `pyproject.toml` under `[project.optional-dependencies]` and in `all`;
   - add its install hint to `_INSTALL_HINTS` in `src/caketool/core/deps.py`;
   - import it inside the function that needs it, never at module top level; guard that
     function with `@require_dependencies(...)`, or register the plugin lazily with
     `plugins.register_lazy(kind, name, "module:Name")`.
2. **Protocol first, plugins everywhere.** Each extension point (data source, feature
   engine, selector, model adapter, tracker, registry, splitter, check, drift metric,
   tuner) is a `typing.Protocol` or ABC, and
   implementations are looked up by name in `caketool.core.registry.plugins`. Config
   fields such as `model.type` or `tracking.backend` are plugin names. Third-party
   plugins use the `caketool.plugins` entry-point group (`"<kind>.<name>"`).
3. **Local first.** Everything works without a server: the local tracker and registry
   store SQLite + files under `.caketool/`. MLflow and W&B are alternative backends with
   the same interface.
4. **Every run is reproducible.** A run records the resolved config and its hash, the
   seed, the environment snapshot, the git state and the data/split fingerprints, so
   `caketool reproduce <run_id>` can re-run it.
5. **ML correctness first.** A result that looks good but is wrong is the worst bug here.
   - No leakage: fit statistics, encoders and early stopping on training data only;
     time-based splits put only rows strictly before the cutoff in training.
   - Reproducible: anything random takes the run seed.
   - Robust to messy data: NaN, infinities, constant columns, bool and categorical dtypes,
     empty inputs. Fail with a clear `CaketoolError` subclass rather than return a
     silently wrong number.
   - Compatible with pandas 2 and 3.
6. **Familiar APIs.** Estimators follow scikit-learn conventions (`fit` / `transform` /
   `predict`, `fit` returns `self`, hyperparameters in `__init__`).
7. **Public API.** Users import from the package namespaces (`caketool.core`,
   `caketool.tracking`, …) and the names re-exported in `caketool/__init__.py`. The API
   is stable since 2.0.0 and follows semantic versioning: minor releases only add
   (new optional fields, kwargs, metrics, plugins); renaming or removing a public name is
   a breaking change marked with `!` and waits for the next major version.
   A new config field must not change the hash of existing configs: list it in the
   section's `_omit_when_default` so it is left out of the resolved config while unset,
   and add the old hash to a test.

## Commands

```bash
# Setup
conda create -n caketool python=3.10 && conda activate caketool
pip install -e ".[dev,all]"
pre-commit install                    # ruff + ruff-format, nbstripout for notebooks

# Lint, format, test (what CI runs)
ruff check src/ tests/ --fix
ruff format src/ tests/
pytest tests/ -v --tb=short

# Packaging smoke test (CI job package-smoke): clean venv, built wheel, core deps only
python -m build --wheel && python -m venv /tmp/smoke && /tmp/smoke/bin/pip install dist/*.whl
PATH="/tmp/smoke/bin:$PATH" bash examples/smoke.sh

# Docs
pip install -e ".[docs]"
pdoc caketool caketool.core caketool.serving   # preview at http://localhost:8080 (docs.yml lists every module)
```

The docs site is MkDocs (blog in `docs/`) plus the pdoc API reference built into
`docs/api/`. `mkdocs.yml` inherits `.mkdocs/base.yml`, which CI fetches from
`mazino2d/github-workflows`; a local `mkdocs serve` needs that file.

## Layout

```text
src/caketool/core/        Config schema (Pydantic), plugin registry, seed, env capture, errors, logging, deps
src/caketool/data/        Data quality checks, dataset/split fingerprints, schema, splitters
src/caketool/features/    Feature plans, expression language, engines (pandas, SQL: DuckDB/BigQuery), feature selection,
                          feature groups and catalogs (local, dbt), dbt export and verify
src/caketool/modeling/    Model adapters, preprocessing, metrics, evaluator, tuning, Trainer
src/caketool/tracking/    Run context, local SQLite/file tracker, MLflow/W&B adapters
src/caketool/registry/    Model versions, aliases, promotion gates; local and MLflow registries
src/caketool/serving/     Model bundle, predictor (schema-checked), prediction log, FastAPI app
src/caketool/monitoring/  Reference profiles, drift detection, delayed ground-truth performance
src/caketool/pipelines/   End-to-end lifecycle functions
src/caketool/cli/         Typer app behind the `caketool` command
tests/test_<area>.py      pytest suite; pythonpath = src, so import caketool directly
examples/                 smoke.sh (run by CI against the built wheel), end_to_end/ (tested),
                          kaggle/<competition>/ dogfood notebooks
docs/blog/posts/          "ML Modeling 101" blog posts; docs/index.md lists them
```


## Code conventions

- Type hints with Python 3.10+ syntax: `X | None`, `list[str]`, `dict[str, float]`,
  `Literal["a", "b"]` for constrained strings.
- numpy-style docstrings (`Parameters`, `Returns`, `Raises`, `Examples`) on every public
  function and class; the API reference is generated from them.
- Re-export public names explicitly: `from .module import Name as Name` (or list them
  in `__all__`).
- Naming: `PascalCase` classes, `snake_case` functions, `UPPER_SNAKE_CASE` constants,
  `_prefix` for private helpers.
- Ruff with line length 120 (`pyproject.toml`); do not add other formatters.
- When the public API changes, update the package docstring and the README in the same PR.

## Testing

- pytest, tests grouped in classes (`class TestFoo`) with fixtures for shared data.
- Every bug fix comes with a test that fails without it; new code covers the edge cases
  in principle 3.
- Optional backends are tested with fakes injected through `sys.modules` (or
  `monkeypatch.setitem(sys.modules, name, None)` to simulate a missing extra) so the suite
  runs without servers or credentials.
- Keep tests fast and deterministic: small synthetic data, fixed seeds.

## Workflow

- Never push to `main`. Branch → PR → CI → squash merge.
- Commits and PR titles use Conventional Commits (`feat(model): …`, `fix(metric): …`);
  `!` marks a breaking change.
- CI (`.github/workflows/`) calls the shared workflows in `mazino2d/github-workflows`.
  The required check `ci / gate` runs ruff and pytest on Python 3.10; `ci-compat` runs
  pytest on 3.11 and 3.12; `package-smoke` installs the built wheel in a clean venv and
  runs `examples/smoke.sh`. When a CLI command lands, add it to `examples/smoke.sh`.
- Releases: the version comes from git tags (setuptools-scm); tags must be on `main`.
  `vX.Y.ZaN` / `vX.Y.ZbN` publish pre-releases to PyPI (`pip install --pre`), `vX.Y.Z`
  publishes a stable release and deploys the docs site. Do not use `rc` tags (they go to
  TestPyPI). A version on PyPI can never be replaced: tag only when CI is green.

## Definition of Done

- `ruff check` and `pytest` pass locally; CI is green.
- New behaviour and bug fixes have tests, including edge cases.
- Docstrings, package docstring and README match the new API.
- New dependencies sit behind an extra.
