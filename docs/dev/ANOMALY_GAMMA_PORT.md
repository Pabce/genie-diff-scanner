# H3 anomaly-mediated neutrino photon production

`models.anomaly_gamma.total` implements the native H3 **total-only** contract.
The source is `H3AMNuGammaPXSec.cxx` at pinned GENIE commit `b230cbdd`, credited
to Costas Andreopoulos and the GENIE Collaboration. Existing local-use and
attribution terms in [the inclusive plan](FULL_GENIE_PORT_PLAN.md) apply.
No upstream source or external physics table is bundled in the production module.

Native `Integral` is `2.2e-41 cm² E⁶ (0.1 Gw)⁴` below and including half the
native mean nucleon mass, and zero above it. The sole active XML control is
`AMNuGamma-Gw`, default 20. Negative values retain the native fourth-power
behavior; zero coupling has a valid zero first derivative. The cm² conversion
and mean nucleon mass are explicit pinned constants, not XML fit coordinates.
E is explicitly the struck-nucleon-rest energy (`ProbeE(kRfHitNucRest)`),
equal to laboratory energy only for a stationary hit. These direct-state native
fixtures use stationary hits; neither kernel nor adapter supplies a nuclear boost.

Each requested proton/neutron contribution carries Z/N unless the explicit
free-nucleon bit is selected. A complete nuclear total sums the allowed species.
This formula does not fold momentum, binding or photon-angle distributions.
The port declares six neutrino/antineutrino probes on nucleon/nuclear targets.
Native `Integral` itself lacks a process check; the standalone API requires
the declared neutrino/nucleon contract and distinguishes malformed numeric input
from physical zeros. Native `XSec` returns the constant-one placeholder and is
intentionally unavailable as a differential spectrum.

The [v2 campaign](../../audit/full-port-execution-2026-10-31/anomaly-gamma/qualification-v2/summary.json)
contains eight fresh configurations, each with 768 rows: all six probe signs and
flavors; free proton/neutron, C12, Ar40 and Pb208; both allowed species;
ordinary/free-nucleon flags; zero, interior and hard-cutoff energies. Maximum
relative value error is 3.33e-16 against an 8e-14 budget. Two-step native Gw
finite differences agree within 2.00e-9 relative to nominal values (1e-7 budget).
Zero/negative/interior coupling configurations are also checked. The power-law
derivative applies within smooth energy intervals; the hard energy cutoff has
no two-sided energy derivative (the Gw derivative remains defined there).
Overflowing inactive powers are masked before
evaluation, preserving finite zero derivatives above the cutoff.

Receipts identify the native source, build command/binary, active XML namespace,
PDG catalogues and actually loaded libraries. Initial v1/v2 attempts rejected
incomplete/redundant explicit XML lists before promotion and remain preserved.
The generic direct-oracle helper now accepts resolved XML present in its fully
hash-locked namespace, including the actual CMC `ModelConfiguration.xml`.
This only removes a redundant identity-list requirement; namespace drift still
invalidates cached results. A regression checks both fresh/cache acceptance and
rejection after that CMC file changes.

The [standalone check](../../audit/full-port-execution-2026-10-31/anomaly-gamma/standalone/result.json)
passes four eager/JIT/operator cases in an isolated process without native
imports, calls, images or reference-tree reads. The 768-point warm value batch
takes about 3.2 microseconds in this local fixture, excluding compilation and
preparation. This is a narrow kernel timing, not inclusive-fit throughput.

This slice does not complete P17, the full port or tune dispatch. H3 is a
total-only provider whose interaction-list accounting must remain explicit in
composition; its placeholder density cannot fill an absent distribution.

[Independent review](../../audit/full-port-execution-2026-10-31/review-anomaly-gamma/REVIEW.md)
reproduces all 768 baseline values from the scalar source equation, verifies all
eight native archives and current source identities, and closes the energy-frame
clarification. No finding remains in that declared H3/helper scope.
