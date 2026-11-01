# Developing Nieves provider composition

`nuclear_nieves_provider.differential_at_potential` extends the fixed-state
Nieves kernel to an explicit empty-target nuclear-provider branch and portable
Fermi table. It keeps the already sealed local/Coulomb modules unchanged.
The new kernel has passed a source review and three composition, inactive-input
and invalid-input tests. Its independent native value pilot is pending; no new
value, gradient, average or total qualification is asserted here.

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
different averaged tensor moments; it is an unsupported discrete physics branch,
not an inactive logging control. In the ordinary accepted negative-imU branch,
the Lindhard table is not an extra smooth normalization: its actual effect on
support and vetoes must be preserved, including any moving-boundary effect in a
future integral.

The isolated observer selects actual LocalFGM or FGMBodekRitchie children,
checks the actual empty-target branch and table pointer, and exports the full
known Default/SuSA table together with distinct binding, Pauli and Lindhard
inputs. It checks the linked public native density against an independent
coordinate/prefactor path at the native default potential for every state.
The pending pilot uses BR, Default/SuSA, RPA on/off and Coulomb on/off at fixed
C12/Ar40/Pb208 states. No random generator or state-average law is substituted.
