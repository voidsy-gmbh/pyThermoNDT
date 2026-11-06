# Contributing to PyThermoNDT

Thank you for your interest in contributing to PyThermoNDT! This document provides guidelines and instructions for contributing to the project.

## Pull Request Process

First of all, any contributions to the project are welcome! If you want to contribute, please follow these steps:

1. Create a feature branch from `main`.
2. Make your changes and update the documentation if necessary.
3. Add or update tests for any new or modified functionality.
4. Ensure your code passes all tests and pre-commit hooks.
5. Submit a pull request with:
   - A clear and concise title that describes the changes (this will later appear in the changelog)
   - An appropriate label (this is important for automated changelog generation, see [release.yml](.github/release.yml))
   - A clear description of:
     - What problem your PR solves
     - The changes you've made
     - Any relevant issue numbers

Your pull request will be reviewed by the maintainers, who may request changes or provide feedback.

## Setting Up Development Environment

There are two recommended ways to set up your development environment:

### Option 1: Using UV / Pip (Recommended)

Using uv/Pip is recommended as it is faster and more lightweight than Conda:

```bash
# Set up the virtual environment
uv venv

# Install the package itself in development mode and dev dependencies
uv pip install -e . --group dev
```

This creates a virtual environment called `venv` with all necessary dependencies and installs PyThermoNDT in editable mode. Changes to the source code will immediately be reflected without having to reinstall the package (see [setuptools documentation](https://setuptools.pypa.io/en/latest/userguide/development_mode.html) for more information).

If you don't want to use uv, you can also use pip:

```bash
# Create virtual environment
python -m venv venv

# Activate the environment
source venv/bin/activate  # Linux/macOS
venv\Scripts\activate.bat  # Windows

# Install the package itself in development mode and dev dependencies
pip install -e . --group dev
```

### Option 2: Using Conda

The dependencies for development are specified in [environment.yml](environment.yml).

```bash
# Create conda environment from the environment file
conda env create -f environment.yml
```

This creates a conda environment called `pythermondt-dev` with all necessary dependencies installed in development mode.

### Pre-commit Hooks

This project uses pre-commit hooks to enforce code quality standards. The hooks automatically check and fix common issues like trailing whitespace, end-of-file issues, and run Ruff for code formatting and linting. For this project it is highly recommended to use pre-commit hooks to ensure code quality.

To set up pre-commit hooks:

1. Make sure you have installed the development dependencies as described above.

2. Install the pre-commit hooks:
   ```bash
   pre-commit install
   ```

3. The hooks will now run automatically on every commit. If you want to run them manually, use:
   ```bash
   pre-commit # Runs only on staged files
   pre-commit run --all-files # Runs on all files
   ```

Pre-commit configuration is defined in `.pre-commit-config.yaml` and includes:
- Basic formatting fixes (trailing whitespace, end-of-file fixer)
- YAML and TOML syntax checking
- Large file detection
- Security checks (detect private keys, zizmor for GitHub Actions workflow security)
- Ruff for code linting and formatting

After you have set up the environment and installed the pre-commit hooks, you can start developing.

If you are using VSCode, make sure to select the correct interpreter for the environment you have created to enable proper autocompletion.
For more information see the [VSCode documentation](https://code.visualstudio.com/docs/python/environments).

## Code Quality and Validation

This project uses automated testing, linting, and code formatting to maintain code quality.

### Running Tests

Tests are written using pytest and are located in the [tests](tests/) directory.

```bash
# Run all tests
pytest

# Run a specific test
pytest tests/test_file.py::test_name

# Filter tests by name
pytest -k test_name
```

### Property-Based Tests

Use Hypothesis to test general invariants across generated inputs. Keep explicit tests for regressions and transform chains.

```bash
uv run pytest tests/transforms/test_sampling_properties.py --benchmark-skip
```

Generate small CPU tensors and create a fresh container for each example. Disable per-example deadlines for PyTorch tests
to allow for initialization and scheduling delays. Use benchmarks for performance checks.

### Cloud Tests

Tests marked with `cloud` read test data from a private cloud store. They run in CI and are skipped locally by default. Maintainers with access can enable them as described in [tests/support/remote_data.py](tests/support/remote_data.py).

#### Regenerating Expected Outputs

Create a Git-ignored `.env` file in the repository root:

```dotenv
TEST_ACCOUNT_URL=https://<account>.blob.core.windows.net/
TEST_CONTAINER_NAME=<container>
TEST_PREFIX=<prefix> # optional
```

Authenticate with `az login`, then select a source file or parser folder relative to the integration root, `<TEST_PREFIX>/integration/`. Test IDs use the same paths, e.g. `test_file_format_matches_expected[edevis/panel_run03.ThermoVis]`:

```bash
uv run scripts/regenerate_integration.py edevis/panel_run03.ThermoVis
uv run scripts/regenerate_integration.py edevis/panel_run03.ThermoVis --upload
```

Omit the path to select all files. Shell variables override `.env`; `REMOTE_TESTS=1` is not required.

The tool prints differences and saves new or changed outputs under `expected-review/<type>/<source filename>.expected.hdf5`; use `--output` for another folder. Each run replaces earlier review files of the selected pairs. Each report names `container1`, the stored expected output, and `container2`, the parsed source file.

By default, Azure is read-only. Add `--upload` to get a numbered list of new and changed files after regeneration. Select files as `1,3`, `2-4` or `all`, then confirm with `y`; Enter cancels. Uploads overwrite the current expected outputs, so enable Azure versioning for recovery.

To add a sample, upload it with its original filename. Run the tool without `--upload` and inspect the local output. Then rerun with `--upload` and confirm. The integration test fails until `<source filename>.expected.hdf5` exists next to the source in Azure.

Uploads require successful regeneration and confirmation. If an upload fails, earlier uploads are not undone. Local files are always kept.

### Performance Benchmarking

PyThermoNDT includes a benchmarking framework for measuring transform performance using [pytest-benchmark](https://pytest-benchmark.readthedocs.io/).

```bash
# Run all benchmarks
pytest tests/benchmark/ --benchmark-only

# Run only local benchmarks (no cloud data access)
pytest tests/benchmark/ --benchmark-only -m "local"

# Benchmark specific transforms
pytest tests/benchmark/ --benchmark-only -k "ApplyLUT"
```

Use the `-m "local"` marker to run benchmarks without requiring AWS credentials.

###  Code Formatting and Linting

The project uses [Ruff](https://docs.astral.sh/ruff/) for code formatting and linting to maintain consistent code quality. Ruff combines functionality from multiple tools (black, flake8, isort, pylint, etc.) into a single, fast package written in Rust.

#### Running Ruff

```bash
# Format code
ruff format

# Check for any linting issues
ruff check

# Check and fix linting issues where possible
ruff check --fix
```

Optionally, you can install the [VSCode extension for Ruff](https://marketplace.visualstudio.com/items?itemName=charliermarsh.ruff) for real-time feedback.

### Workflow Security Auditing

The project uses [zizmor](https://docs.zizmor.sh/) to audit the GitHub Actions workflows for security issues. CI runs it on pull requests, pushes to `main`, and weekly; findings are surfaced under the Security tab (code scanning). The pre-commit hook runs it on changed workflow files.

You can run zizmor directly without installing it:

```bash
uvx zizmor . --persona regular # Audits all workflows in the repository; the "." is required
```

## Versioning

The package version is defined statically in `pyproject.toml` (`[project].version`) following [PEP 440](https://peps.python.org/pep-0440/) using the canonical `.dev0` form for developmental releases. The `__version__` attribute on the `pythermondt` package is populated at runtime via `importlib.metadata.version("pythermondt")`.

### Release Workflow

This project uses an automated release workflow with GitHub Actions and [`uv version`](https://docs.astral.sh/uv/reference/cli/#uv-version). Manually updating the version string should be avoided. If you really need to, use `uv version --bump stable` for release stabilization, or derive an explicit development version with `uv version --bump <component> --dry-run --short` and append `.dev0`.

#### Release Branch Convention

- The `main` branch always carries a `.dev0` suffix (e.g. `0.3.7.dev0`).
- Release branches carry the stable version (e.g. `0.3.7`).
- Git tags are created **manually** on the merge commit when publishing a release — the automated workflows never create tags.

#### Steps to Release

1. **Prepare Release Branch:**
   - Manually trigger the [Prepare Release workflow](https://github.com/voidsy-gmbh/pyThermoNDT/actions/workflows/prepare_release.yml) on the `main` branch
   - This workflow:
     - Creates a `release/X.Y.Z` branch
     - Bumps the version by removing the `.dev0` suffix (`uv version --bump stable`)
     - Commits the bump and pushes the release branch
     - Updates architecture diagrams on the release branch

2. **Create and Merge Release PR:**
   - Manually create a pull request from `release/X.Y.Z` to `main`
   - Wait for automated checks (tests and code quality) to pass
   - Review and merge the PR

3. **Publish Release:**
   - Go to GitHub's [releases page](https://github.com/voidsy-gmbh/pyThermoNDT/releases)
   - Click "Draft a new release"
   - Create a new tag: `X.Y.Z` on the merge commit on `main`
   - Set title: `vX.Y.Z`
   - Generate release notes
   - Click "Publish release"

4. **Automatic Post-Release:**
   - Publishing triggers the [Post-Release workflow](https://github.com/voidsy-gmbh/pyThermoNDT/actions/workflows/post_release.yml) which:
     - Builds the package from the release tag
     - Publishes to PyPI
     - Signs and uploads artifacts to the GitHub release
     - Bumps `main` to the next patch version with a `.dev0` suffix (e.g. `0.3.8.dev0`)
