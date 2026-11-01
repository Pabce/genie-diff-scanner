# Nieves optional averaged tensor dependency

This developing module implements the defined bound-nucleus branch of
`NievesQELCCPXSec` with `PrintDebugData=true`. The selector changes the tensor:
the ordinary on-shell momentum and its products become the first and second
Lindhard moments. It is not only a logging switch.

The standalone helper takes explicit `t0`, `r00`, form factors and polarization.
It retains the six native tensor entries, metric signs, antisymmetric term,
and signed finite results. The owning caller must apply the native `imU >
kASmallNum` veto and resolve provider ordering, support and RPA reset. This is
not a cross section or a state average. Values, derivatives and production
composition are not yet qualified.

The independent source review found no moment, contraction or observer mismatch
in this restricted branch. Three structural checks pass: the zero-variance
stationary limit, the affine moment dependence with JVP/VJP, and malformed
versus finite signed moments. The separate native observer builds successfully;
its four-profile, 64-point native value pilot is pending.

The native observer calls linked `CNCTCLimUcalc` and `LmunuAnumu` for bound
nuclei with `assume_free=false`. It records actual LocalFGM/BR selectors,
Default/SuSA table entries, RPA state, FF registries and returned moments. Its
private-header access changes no GENIE source or object layout. The debug
output filename and two diagnostic-only scalars are initialized explicitly in
that isolated process, avoiding unrelated uninitialized logging fields.

The free/OnShell debug branch reads uninitialized `t0/r00` in the pinned native
source and remains unsupported. The source-backed disposition is in
[debug-tensor-disposition-v1](../audit/full-port-execution-2026-10-31/nuclear-nieves/debug-tensor-disposition-v1/disposition.json).
Ordinary `PrintDebugData=false` kernels and their existing receipts are unchanged.
