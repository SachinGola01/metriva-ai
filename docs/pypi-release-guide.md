# MetrivaAI PyPI & TestPyPI Release Guide

This guide documents the reproducible release, validation, and **Trusted Publishing (OIDC)** workflow for **MetrivaAI** (`metriva-ai`, Python package `metriva`).

---

## 1. Architecture & Windows `nh3` Behavior

### Root Cause of Local `twine check` Failure on Windows

Running `python -m twine check dist/*` on Windows hosts with **Smart App Control / Windows Application Control (WDAC)** fails with:

```text
ImportError: DLL load failed while importing nh3:
An Application Control policy has blocked this file.
```

Through dependency chain `twine -> readme_renderer -> nh3`:

- `metriva-ai` itself is **100% pure Python** (`py3-none-any`), contains no native `.pyd`/`.dll` binaries, and declares valid PEP 621 / PEP 639 metadata.
- `twine` (>= 6.2) uses `readme_renderer`, which depends on `nh3` (built as an unsigned compiled Rust binary `nh3.pyd`).
- Windows Smart App Control blocks loading unsigned `nh3.pyd`. **Never disable Windows security policies or download third-party DLL files to bypass this check.**
- Local scripts run full archive cleanliness and `pkginfo` metadata validation offline, while [`.github/workflows/package-release-check.yml`](../.github/workflows/package-release-check.yml) executes the authoritative `twine check --strict dist/*` validation on clean `ubuntu-latest` runners across Python `3.10–3.13`.

---

## 2. Isolated Windows Release Environment Commands

All local release packaging runs inside `.venv-release/` so `.venv/` and global Python remain untouched. Run these commands from the repository root (`E:\MetrivaAi\metriva-ai`):

1. **First-time setup (Python 3.13):**
   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts/release/setup-release.ps1
   ```
2. **Build clean wheel & source distribution (`dist/`):**
   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts/release/build-package.ps1
   ```
3. **Validate archive metadata, cleanliness & Twine check:**
   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts/release/check-package.ps1
   ```
   *(Expect offline metadata + archive cleanliness checks to pass cleanly on Windows; if `twine check` reports Windows Smart App Control blocking `nh3.pyd`, verify the GitHub Actions Ubuntu run on `.github/workflows/package-release-check.yml`.)*
4. **Run clean installation matrix (`core`, `[web]`, `[vision]`, `[nlp]`, `[timeseries]`, optional `-IncludeAllExtra`):**
   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts/release/test-install.ps1
   # Include heavy optional frameworks ([all] - PyTorch/TensorFlow/XGBoost/SHAP):
   powershell -ExecutionPolicy Bypass -File scripts/release/test-install.ps1 -IncludeAllExtra
   ```
5. **Clean build artifacts safely:**
   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts/release/clean-release.ps1
   ```

---

## 3. Supported Python & Extras Compatibility

- **Python Versions:** `>= 3.10` (`3.10`, `3.11`, `3.12`, `3.13`).
- **Base Core (`pip install metriva-ai`):** Installs only lightweight dependencies (`pydantic>=2.0`, `numpy>=1.26`, `scikit-learn>=1.4`, `typer`, `rich`) and registers the `metriva` CLI command.
- **Extras:**
  - `metriva-ai[web]`: Local Agent & FastAPI backend (`fastapi`, `uvicorn`, `httpx`, `python-multipart`).
  - `metriva-ai[vision]`: Image inspection & robustness (`pillow`).
  - `metriva-ai[nlp]`: Lexical/NLP evaluation helpers (`nltk`).
  - `metriva-ai[timeseries]`: Temporal analysis & statistics (`pandas`, `scipy`).
  - `metriva-ai[reporting]` / `[pdf]`: PDF report export (`reportlab`).
  - `metriva-ai[all]`: Combines all framework adapters, domain extras, explainability (`shap`), reporting, and web packages.

---

## 4. PyPI & TestPyPI Account + 2FA Setup

1. Create accounts on both:
   - **TestPyPI:** https://test.pypi.org/account/register/
   - **PyPI:** https://pypi.org/account/register/
2. Enable **Two-Factor Authentication (2FA)** on both accounts (PyPI requires 2FA before publishing). Use an authenticator app (TOTP) or security key and store recovery codes securely offline.
3. **Do not create long-lived `.pypirc` API tokens or commit any token into Git.** Use **Trusted Publishing (OIDC)** instead.

---

## 5. Configure GitHub Actions Trusted Publishing (OIDC)

Configure Trusted Publishers on **both** TestPyPI and PyPI before publishing:

1. In PyPI / TestPyPI -> **Your Account -> Publishing -> Add a new pending publisher**:
   - **PyPI Project Name:** `metriva-ai`
   - **Owner:** `SachinGola01`
   - **Repository name:** `metriva-ai`
   - **Workflow name:** `publish-pypi.yml` (once you add your release publishing workflow)
   - **Environment name:** `testpypi` (on TestPyPI) and `pypi` (on PyPI)
2. Create matching GitHub Repository **Environments** (`Settings -> Environments`) named `testpypi` and `pypi` (recommend adding **Required reviewers** on the `pypi` environment so production releases require explicit maintainer click-approval).
3. Reference OIDC workflow (add under `.github/workflows/publish-pypi.yml` only when ready to enable automated publishing):

```yaml
name: Publish to TestPyPI / PyPI
on:
  release:
    types: [published]
  workflow_dispatch:
    inputs:
      target:
        type: choice
        default: testpypi
        options: [testpypi, pypi]

jobs:
  build:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.13"
      - run: |
          python -m pip install --upgrade pip
          python -m pip install "setuptools>=77.0.3,<86" "build>=1.2.2" "twine>=6.2.0"
          python -m build
          python -m twine check --strict dist/*
      - uses: actions/upload-artifact@v4
        with:
          name: release-dist
          path: dist/

  publish-testpypi:
    if: github.event_name == 'workflow_dispatch' && inputs.target == 'testpypi'
    needs: build
    runs-on: ubuntu-latest
    environment: testpypi
    permissions:
      id-token: write
    steps:
      - uses: actions/download-artifact@v4
        with:
          name: release-dist
          path: dist/
      - uses: pypa/gh-action-pypi-publish@release/v1
        with:
          repository-url: https://test.pypi.org/legacy/

  publish-pypi:
    if: github.event_name == 'release' || (github.event_name == 'workflow_dispatch' && inputs.target == 'pypi')
    needs: build
    runs-on: ubuntu-latest
    environment: pypi
    permissions:
      id-token: write
    steps:
      - uses: actions/download-artifact@v4
        with:
          name: release-dist
          path: dist/
      - uses: pypa/gh-action-pypi-publish@release/v1
```

---

## 6. Version Bumping Checklist

Always update versions atomically before tagging a release:

1. `pyproject.toml` -> `[project] version = "X.Y.Z"`
2. `src/metriva/_version.py` -> `__version__ = "X.Y.Z"` and `__version_info__ = (X, Y, Z)`
3. `CHANGELOG.md` -> Add release heading `## [X.Y.Z] - YYYY-MM-DD`
4. Verify locally via `scripts/release/build-package.ps1`, `scripts/release/check-package.ps1`, and `scripts/release/test-install.ps1`.

---

## 7. Publishing & Verification Steps

### Step A: Publish to TestPyPI & Verify Clean Install

1. Trigger the TestPyPI workflow (or after OIDC setup, dispatch `publish-testpypi`), or temporarily using an interactive short-lived upload session if testing manually via Ubuntu.
2. Verify installation from TestPyPI in a brand-new temporary environment:

```powershell
python -m venv $env:TEMP\testpypi-verify
& $env:TEMP\testpypi-verify\Scripts\python.exe -m pip install --upgrade pip
& $env:TEMP\testpypi-verify\Scripts\python.exe -m pip install `
  --index-url https://test.pypi.org/simple/ `
  --extra-index-url https://pypi.org/simple/ `
  "metriva-ai==0.1.0"
& $env:TEMP\testpypi-verify\Scripts\metriva.exe --help
& $env:TEMP\testpypi-verify\Scripts\metriva.exe doctor
& $env:TEMP\testpypi-verify\Scripts\python.exe -c "import metriva; print(metriva.__version__)"
Remove-Item -Recurse -Force $env:TEMP\testpypi-verify
```

### Step B: Publish Official PyPI Release

1. Ensure `.github/workflows/tests.yml` and `.github/workflows/package-release-check.yml` pass cleanly on `main`.
2. Create and push an annotated Git tag cleanly:
   ```bash
   git tag -a v0.1.0 -m "Release metriva-ai 0.1.0"
   git push origin v0.1.0
   ```
3. Publish a GitHub Release from tag `v0.1.0` (with maintainer approval on the `pypi` GitHub Environment).
4. Verify official installation from PyPI:
   ```bash
   python -m venv /tmp/verify-pypi
   /tmp/verify-pypi/bin/pip install metriva-ai
   /tmp/verify-pypi/bin/metriva doctor
   ```

---

## 8. Recovering from a Failed Release

- **PyPI filenames are permanent:** You can never delete and re-upload the same version/filename (`metriva_ai-0.1.0-py3-none-any.whl`) once uploaded to PyPI/TestPyPI.
- **Never delete unless broken completely:** Instead, **yank** the defective version in the PyPI project UI (`Manage -> Releases -> Options -> Yank`), explaining why (`"Broken packaging metadata; superseded by 0.1.1"`).
- **Cut a patch release (`0.1.1`):** Fix the defect, bump `pyproject.toml`, `src/metriva/_version.py`, and `CHANGELOG.md` to `0.1.1`, run `.github/workflows/package-release-check.yml` + `scripts/release/test-install.ps1`, tag `v0.1.1`, and publish `0.1.1`.
