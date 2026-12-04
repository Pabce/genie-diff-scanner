# Installing genie-diff-scanner

On your own machine: Linux on x86_64 or arm64, or macOS. For lxplus, see
[LXPLUS.md](LXPLUS.md).

You need Python 3.12 or newer, git, about 1 GB of disk and at least 8 GB of
memory. You also need the data bundle, `genie-diff-scanner-data.tar.gz` (about
130 MB): GENIE's configuration and data files at the commit the library was
validated against. It is attached to each
[release](https://github.com/Pabce/genie-diff-scanner/releases) and built with
`scripts/make_data_bundle.sh`.

## 1. Get the code

```bash
git clone https://github.com/Pabce/genie-diff-scanner.git
cd genie-diff-scanner
```

The repository is about 20 MB. The validation records (`audit/`, 22 GB) are
a separate repository that the library and the tune tests do not need; see
[AUDIT_REPOSITORY.md](dev/AUDIT_REPOSITORY.md).

## 2. Unpack the data bundle

At the top of the checkout:

```bash
curl -LO https://github.com/Pabce/genie-diff-scanner/releases/download/v0.1.0/genie-diff-scanner-data.tar.gz
tar -xzf genie-diff-scanner-data.tar.gz
```

This creates `genie-ref/` (GENIE's `config/` and `data/evgen/` at the pinned
commit, recorded in `genie-ref/GENIE_COMMIT`) and `out/tune-census/` (reduced
GENIE splines for the tune tests). Both are ignored by git. The library finds
`genie-ref/` by itself. To keep GENIE elsewhere, set `GENIE_DIFF_SCANNER_GENIE_ROOT` to
a directory holding `config/` and `data/`. `$GENIE` is never used, because a
different GENIE release changes the physics.

## 3. Python environment

Ubuntu 24.04 ships Python 3.12, so a plain venv works:

```bash
sudo apt install python3-venv
python3 -m venv .venv
. .venv/bin/activate
pip install -e '.[test,examples]'
```

Ubuntu 22.04 and older ship Python 3.10, which is too old. Use
[uv](https://docs.astral.sh/uv/) instead. It downloads Python 3.12 and installs
the locked versions from `uv.lock`. It also works on 24.04:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh     # once; then open a new shell
uv sync --python 3.12 --extra test --extra examples
. .venv/bin/activate
```

Install editable (both recipes above do). The tune channels read files
relative to the checkout. The `examples` extra adds matplotlib for the
example plots, and installing the package also installs the `genie-diff-scan`
command ([SCAN.md](SCAN.md)).

## 4. Check the installation

Run every JAX or pytest job through `scripts/memguard.py`, which stops the
job if memory use passes the limit and reports the peak:

```bash
python scripts/memguard.py --limit-gb 8 -- python scripts/smoke.py
python scripts/memguard.py --limit-gb 8 -- pytest -q tests/test_genie_paths.py tests/test_tune_resolve.py
```

`smoke.py` builds G18_10a numu on carbon (QEL, MEC and RES CC), prints the
totals at 1, 2 and 5 GeV and their derivatives in `QEL-Ma` and `RES-Ma`, and
takes one to three minutes, with a peak of about 4.5 GB. The two test files
take seconds. The totals (`totals_per_GeV2`, GeV⁻² per carbon nucleus) should
read, to the digits shown:

| channel | 1 GeV | 2 GeV | 5 GeV |
|---|---|---|---|
| QEL-CC | 1.27265e-10 | 1.31877e-10 | 1.22888e-10 |
| MEC-CC | 3.32463e-11 | 3.69785e-11 | 3.81511e-11 |
| RES-CC | 9.60699e-11 | 2.37055e-10 | 3.38366e-10 |

A longer check, about 10 minutes, compares the tune totals with GENIE's own
splines:

```bash
python scripts/memguard.py --limit-gb 8 --timeout 3600 -- pytest -q tests/test_tune_channels.py
```

## 5. Faster repeat runs

JAX compiles each model on first use. To keep the compiled programs between
runs, add this to `~/.bashrc`:

```bash
export JAX_COMPILATION_CACHE_DIR="$HOME/.cache/genie-diff-scanner-jax"
export JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0
```

On lxplus this roughly halved a repeat smoke run. It does not change any
number.

## What does not work without `audit/`

Many older tests (`test_heading*`, `test_nuclear_*` and others) and most
`scripts/validate_*` scripts read validation records under `audit/`, which is
a separate repository checked out at `audit/` on the development machine.
They fail without it, and many of the scripts still have the original
developer's paths hard-coded. The library, the tune tests
(`tests/test_tune_*.py`, `tests/test_observables_*.py`) and `scripts/smoke.py`
do not read `audit/`.

## How this guide was checked

On 2026-12-03, in clean Ubuntu containers on an lxplus login node (x86_64,
16 cores), from the repository's files without `audit/` plus the data
bundle, following steps 2 to 5 as written (step 1 then used a sparse clone,
before `audit/` became a separate repository):

| system | Python | install | smoke, cold / warm cache | tests |
|---|---|---|---|---|
| Ubuntu 24.04.5, venv | 3.12.3 (system) | 27 s | 110 s / 52 s | quick 10 passed; `test_tune_channels.py` 78 passed in 8.7 min |
| Ubuntu 22.04.5, uv 0.13.12 | 3.12.16 (uv) | 6 s | 110 s / 51 s | quick 10 passed |

Smoke values agree with the development Mac to 1.7e-13 (totals) and 3.7e-14
(Jacobian). Other tune and observable test files were not run there. Rerun
the check after changing the install path with
`bash scripts/ubuntu-check/check.sh`; the numbers are in
`validation/ubuntu_install_summary.json`.
