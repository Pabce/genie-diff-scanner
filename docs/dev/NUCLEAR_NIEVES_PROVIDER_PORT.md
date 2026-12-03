# Developing Nieves provider composition

`nuclear_nieves_provider.differential_at_potential` extends the fixed-state
Nieves kernel to an explicit empty-target nuclear-provider branch and portable
Fermi table. It keeps the already sealed local/Coulomb modules unchanged.
The new kernel has passed a source review and three composition, inactive-input
and invalid-input tests. Its independent native value pilot now passes 144
fixed states with maximum relative difference 1.907e-13 under the unchanged
3e-11 gate. This is a bounded value profile; gradients, averages and totals
remain unqualified.

Native `IntegralNuclearModel::ModelType(Target())` selects the branch. The empty
target matters: a target-specific `NuclearModelMap` child cannot establish this
selector. The table branch changes the ordered Lindhard Fermi pair. Nuclear
and central densities and symmetric RPA Fermi momentum still follow the native
local density. Binding and Pauli-blocker inputs are separate explicit state
inputs; they must be resolved from their own actual consumers.

The static `do_coulomb` selector retains the native physical transfer when off
and ignores the explicit potential. The relative Q-value shift remains live.
With Coulomb on, the physical lepton tensor, local-energy support and correction
factor match the earlier explicit-potential kernel. OnShell disables RPA,
Lindhard and Pauli as before, while Coulomb remains selectable. Active malformed
table inputs cannot disappear into a physical zero. Raw numerical errors are
unknown and gradients remain unqualified.

This is the ordinary `PrintDebugData=false` tensor. The native true branch uses
different averaged tensor moments; it is outside this module and has a separate
[developing composition](NUCLEAR_NIEVES_AVERAGED_PROVIDER_PORT.md), not an
inactive logging control. In the ordinary accepted negative-imU branch,
the Lindhard table is not an extra smooth normalization: its actual effect on
support and vetoes must be preserved, including any moving-boundary effect in a
future integral.

The isolated observer selects actual LocalFGM or FGMBodekRitchie children,
checks the actual empty-target branch and table pointer, and exports the full
known Default/SuSA table together with distinct binding, Pauli and Lindhard
inputs. It checks the linked public native density against an independent
coordinate/prefactor path at the native default potential for every state.
The completed [value pilot](../../audit/full-port-execution-2026-10-31/nuclear-nieves-provider/pilot-v1/summary.json)
uses BR/Default with RPA off/on and BR/SuSA with RPA on, Coulomb off/on. Each
profile covers 36 C12/Ar40/Pb208 states at E=8 GeV, all six CC flavors/signs,
UseNuclearModel/OnShell, momentum (0.13,-0.08,0.2) GeV, removal 0.025 GeV,
radius 1.3 fm and fixed COM angles. The selected Q-value shifts are 0.08 for
C12 and 0.03 otherwise. Native default Coulomb potentials are explicit inputs;
this pilot does not certify a newly integrated potential or its derivatives.
No random generator or state-average law is substituted.
