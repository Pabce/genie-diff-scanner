# Scripts

For users:

| Script | Purpose |
| --- | --- |
| `memguard.py` | run a command with a memory limit and report its peak (`python scripts/memguard.py --limit-gb 8 -- python job.py`) |
| `make_parameter_reference.py` | regenerate [docs/PARAMETERS.md](../docs/PARAMETERS.md) |
| `smoke.py` | installation check: a G18_10a numu-C12 total and its derivatives, with expected values in [docs/INSTALL.md](../docs/INSTALL.md) |
| `make_data_bundle.sh` | pack the GENIE configuration and data the library reads into `genie-diff-scanner-data.tar.gz` |
| `lxplus/` | install and run on CERN lxplus and HTCondor ([docs/LXPLUS.md](../docs/LXPLUS.md)) |
| `ubuntu-check/` | test the install guide in clean Ubuntu containers |

Everything else here is a development driver: `build_*_reference.py` writes a
native GENIE reference, and `validate_*`, `qualify_*`, `check_*` and `seal_*`
compare against it. These belong to the port reports in
[docs/dev/](../docs/dev/README.md). Many of them read the native records in
`audit/` (a separate repository) or a local GENIE build, with paths of the
development machine.
