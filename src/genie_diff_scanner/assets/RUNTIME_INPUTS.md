# Runtime inputs copied from the audit records

The tune channels read these three files at run time. They used to be read
from `audit/`, which is now a separate repository (see
`docs/dev/AUDIT_REPOSITORY.md`); each is a byte-for-byte copy of the record named
below, as of 2026-12-03.

| file | audit record | sha256 |
|---|---|---|
| `coherent_rs_pion_table.json` | `full-port-execution-2026-10-31/coherent-rs/pilot-v3/fixture.json` | `b93ab2c3384f6f07791ae9f98d44335177501c3d44a38ef7dd183bbe9f4caf5f` |
| `coherent_bs_pion_inputs.json` | `full-port-execution-2026-10-31/coherent-bs/source/pion-inputs.json` | `9f40f8893098b1f076a875cc05b3224c2babb1c8036b8dfdc230cdbf987b04d8` |
| `diffractive_rein_inputs.json` | `full-port-execution-2026-10-31/diffractive/standalone-integrals-tau-v1/inputs.json` | `06bd25f13b26e27121e8cb430e673284ff65f7cae523a3702c14dad0808983c3` |

`coherent_rs_pion_table.json` holds the 60-point pion-nucleon cross sections
compiled into GENIE's `ReinSehgalCOHPiPXSec.cxx`; the channel reads its
`header.table`. The other two are the Berger-Sehgal pion inputs and the Rein
diffractive inputs exported from GENIE.
