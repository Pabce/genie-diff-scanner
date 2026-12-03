# Nieves fixed-state RPA composition

`nuclear_nieves_medium.differential` composes the pinned native QELUtils binding
and COM coordinate with the independently qualified Nieves RPA and tensor
helpers. Its explicit direct-model profile has RPA=true, Coulomb=false, no
QvalueShifter, and LwlynSmithFFCC/Dipole → BBA07/Dipole form factors. The actual
empty-target nuclear-model branch must resolve to LocalFGM. This is not an
ordinary full-tune prediction or a nuclear-state average.

The measure is per nucleus per unit cos(theta*) and phi*, in GeV^-2. Radius
feeds A times the native density, its central value and the ordered
initial/final Fermi momenta. Binding and PauliBlocker inputs remain separate.
The additional antineutrino exchange inside the imaginary Lindhard function
is preserved. The native imU>1e-6 veto precedes the contraction, and the RPA
coefficients CN, CT and CL enter the retained six tensor entries. The physical
initial mass remains in the form factors; the mean physical nucleon mass
enters the tensor. Species count and the native 1/4 convention occur once.

OnShell binding sets the native assume-free bit, disabling RPA, Lindhard and
Pauli effects while retaining species count. Radius and hbarc are inactive in
this branch. Active malformed conditioning inputs remain invalid even where
the cross section would otherwise vanish. Raw numerical errors are NaN and
all successful gradient statuses remain UNQUALIFIED.

The native response itself is negative at some recorded states. The pure
kernel retains those finite signed values with UNQUALIFIED status; they are
not accepted positive densities, fitted away, or silently clipped. The first
pilot's validator incorrectly required positive status for all finite native
responses. Its failure and exact validator-only repair are preserved under
`medium-pilot-v1` and `medium-signed-status-repair-v1`; production arithmetic
and acceptance gates did not change. The corrected value pilot reuses its
verified Pauli-off native vector and independently obtains Pauli-on values.

The evidence lives under
`audit/full-port-execution-2026-10-31/nuclear-nieves/`:

- `medium-pilot-v2` compares 576 native signed responses on C12, Ar40 and Pb208,
  all six neutrino/antineutrino flavors, E=.8/8 GeV, two momenta, two COM
  cosines, UseNuclearModel/OnShell and Pauli off/on. The maximum relative
  difference is 7.82e-12; 96 physical zeros and 20 negative native rows are
  explicitly recorded.
- `medium-xml-v1` checks all 42 FF/model XML coordinates at two native steps on
  72 positive E=8 GeV, cos(theta*)=.6 states. Actual selectors, providers,
  target inputs and ordered Fermi momenta are asserted for every configuration.
  Its summary is the numerical acceptance record; no unrecorded coordinate
  or state-boundary derivative is implied.
- `medium-tests-v1` contains three focused negative-status, OnShell inactivity
  and invalid-conditioning tests.
- `medium-standalone-v1` checks all 72 states and 42-coordinate JVP/VJP
  contractions in an isolated eager/JIT process without native images or
  reference reads. `medium-seal-v1/seal.json` binds these accepted receipts,
  source/configuration/runtime identities and independent source review.

The independent source review is
`review-nuclear-nieves-medium/result.json` (commit 497e8948). The no-RPA kernel,
RPA helper and their previous seals remain unchanged. Coulomb/Qvalue
composition has a separate module and validation profile; the default native
potential integration is not identified with a converged potential. General
Fermi-table dispatch, state-coordinate/moving-boundary derivative acceptance,
radial/momentum averages and native Integral remain unfinished in this scope.
