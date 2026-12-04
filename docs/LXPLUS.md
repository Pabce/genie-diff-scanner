# Running on lxplus

Checked 2026-12-03 on lxplus9120 (EL9.9, 16 cores, shared) and on HTCondor
batch nodes, with LCG's Python 3.12.11 from CVMFS, jax 0.12.0.1 and numpy
2.5.4 from PyPI, and the GENIE config/data of genie-dev b230cbdd6 (clean).

## Layout

Everything lives on EOS, in `/eos/user/<initial>/<user>/genie-diff-scanner`
(`$GENIE_DIFF_SCANNER_HOME`), because AFS quotas are too small for the venv, the GENIE
tree and the compilation cache.

| path | what |
|---|---|
| `repo/` | this repository (without the separate `audit/` repository), `data/local/` when present, and the reduced GENIE splines in `out/tune-census/` |
| `genie-ref/` | `config/` and `data/evgen/` of the pinned GENIE checkout (360 MB); `GENIE_COMMIT` records the commit |
| `venv/` | venv on `/cvmfs/sft.cern.ch/lcg/releases/Python/3.12.11-531c6/x86_64-el9-gcc13-opt`, package installed editable with `[test]` |
| `jax-cache/<cpu>/` | persistent XLA compilation cache, one folder per CPU model and flag set |

## Setup and use

From the Mac, in a checkout:

```bash
bash scripts/lxplus/sync.sh lxplus
```

It pushes the files (tracked and new, not ignored ones), then runs
`scripts/lxplus/install.sh` on lxplus, which builds or refreshes the venv and
prints the GENIE paths it resolves. Rerun it after changing code. Installing
into a fresh venv on EOS takes about 10 minutes; a refresh is quicker.

On lxplus:

```bash
source /eos/user/${USER:0:1}/$USER/genie-diff-scanner/repo/scripts/lxplus/env.sh
cd $GENIE_DIFF_SCANNER_HOME/repo
python scripts/memguard.py --limit-gb 12 -- python scripts/smoke.py
```

or in one step, `scripts/lxplus/run.sh python scripts/smoke.py`.
Long fits belong on HTCondor, not on the shared login node;
`scripts/lxplus/condor.sub` is an example (submit from an AFS directory).

## What changed for lxplus

- GENIE paths. The tune channels read GENIE's XML and data from the Mac's
  genie-dev checkout. They now go through `genie_diff_scanner.genie_paths`:
  `GENIE_DIFF_SCANNER_GENIE_CONFIG` / `GENIE_DIFF_SCANNER_GENIE_DATA`, else
  `GENIE_DIFF_SCANNER_GENIE_ROOT/{config,data}`, else genie-dev. `$GENIE` is not used:
  lxplus's `$GENIE` is an older, locally modified release, whose XML would
  change the physics silently. Without these paths the tune tests skip
  rather than fail.
- Python. lxplus's default `python3` is 3.9; the package needs 3.12.
  `/usr/bin/python3.12` exists on lxplus but not on batch nodes (a venv built
  from it fails there with `python: not found`), so the venv uses LCG's
  Python 3.12 on CVMFS, mounted everywhere.
- HTCondor. lxplus's standard schedds refuse `/eos` paths in a submit file,
  so `condor.sub` and `run.sh` are copied to an AFS directory; `run.sh` then
  finds the EOS install itself.
- Memory guard. `scripts/memguard.py` read free memory only through macOS
  `memory_pressure`; on Linux it now reads `/proc/meminfo`.
- Compilation cache. `env.sh` sets `JAX_COMPILATION_CACHE_DIR`, so XLA
  programs compiled once are reused by later runs on the same CPU type.
  lxplus and batch nodes mix CPU generations and XLA:CPU code targets the
  host's instruction set, hence one cache folder per CPU model and flags.
  It does not change any number. Caching every program (threshold 0 s rather
  than JAX's 1 s) is slightly faster again.

## Checks run on lxplus

| run | result | wall-clock | peak memory |
|---|---|---|---|
| `test_tune_resolve.py`, `test_tune_channels.py` (spline references absent) | 54 passed, 31 skipped | 14.6 min | 3.8 GB |
| `test_tune_channels.py::test_total_matches_official_spline`, `test_tune_g18_10a.py`, `test_observables_neutrino.py`, cold XLA cache | 66 passed | 31.5 min | 6.7 GB |
| `test_genie_paths.py`, `test_tune_resolve.py` (CVMFS venv) | 9 passed | 5 s | 0.2 GB |

The first two runs used the earlier `/usr/bin/python3.12` venv; same jax and
numpy wheels.

`scripts/smoke.py` (G18_10a numu C12: QEL-CC, MEC-CC and RES-CC
totals at 1, 2 and 5 GeV and their Jacobian in QEL-Ma and RES-Ma) agrees with
the Mac to 2e-13 in values and 7e-14 in the Jacobian, on lxplus and on a batch
node. Whole-script times:

| where | XLA cache | seconds |
|---|---|---|
| Mac (M5), reference | none | 43 |
| lxplus9120, 16 shared cores | cold | 178 |
| lxplus9120 | warm, programs over 1 s | 94 |
| lxplus9120 | warm, every program | 84 |
| batch node, 8-core slot | cold | 396 |

lxplus is 2 to 4 times slower than the Mac on the same work: shared, loaded
nodes (load about 14 on 16 cores) and older cores. The cache roughly halves
repeat runs; what remains is tracing and execution. Summary:
`validation/lxplus_portability_summary.json`.
