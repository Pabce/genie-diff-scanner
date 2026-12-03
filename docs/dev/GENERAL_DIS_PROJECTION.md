# Stationary-hit DIS outgoing-lepton projection

`models/dis_projection.py` projects the ordinary QPM/Aivazis xy density to
outgoing energy and lepton cosine for a stationary struck nucleon. The returned
measure is GeV^-3 per dEprime dcos(theta); divide by 2π for a per-sr density.
Native species multiplicity and direct-density flags remain those of the child
model. This is neither a nuclear momentum fold nor a finite angular-bin average.

The map retains the explicit incident mass as well as outgoing and hit masses:
Q² = 2(EEprime - pin pout cos(theta)) - min² - mout², y = (E-Eprime)/E,
and x = Q²/[2M(E-Eprime)]. Its absolute Jacobian is
pin pout/[M E(E-Eprime)]. The incident mass is required: replacing pin by E
changes massive charged-lepton projections. Native QPM/structure-function
approximations inside the xy density remain unchanged.

The native reference independently calls the existing xy-to-W,Q² and
W,Q²-to-Tl,cosine transformations, and evaluates the cross section in W,Q².
It also reconstructs Q² with TLorentzVector differences and checks the inverse
coordinate determinant by finite differences. All 72 QPM and 48 Aivazis cases
pass, including CC/NC/EM, probe signs, massive leptons and separate off-shell hit
masses. Maximum scaled value discrepancy is 9.30e-14; inverse-Jacobian FD error
is below 4.34e-9. The scope is stationary hits, including these explicit
invariant-mass fixtures, without a moving-target approximation.

The coordinate map has no dependence on the represented XML controls. A
separate composition bridge verifies and reuses 151 saved native requests and
payloads from the already qualified xy campaign. It checks new projected AD
against both native FD steps: all 27 QPM/BY coordinates on 33 physical points,
three charm/GRV coordinates on 22 points, and seven charm/BYPDF coordinates on
22 points. The maximum scaled discrepancy is 4.37e-8. This bridge makes no new
native FD calls. Noninvertible or impossible outgoing coordinates from the old
xy fixture list are explicitly excluded and recorded.

Eight x64 geometry tests cover inverse maps, exact determinants, finite
differences, JVP/VJP, malformed inputs and an independently integrated area.
The initial test-only run accidentally used float32; its failure and exact
source are preserved. Enabling the required x64 test configuration passes all
eight without changing production code. Eight isolated production cases pass
value, JIT, JVP and VJP with explicit hash-locked GRV98 data, with no native
imports, libraries, subprocesses or reads of the reference repositories.

[Independent review](../../audit/full-port-execution-2026-10-31/review-dis-projection/REPORT.md)
checks the map and native chain and finds no actionable issue within this scope.
The [seal](../../audit/full-port-execution-2026-10-31/dis-general/projection-seal.json)
links source identities, native records, XML replay and standalone evidence.

The invertible map requires positive hit mass, E above incident mass,
mout < Eprime < E, and a valid cosine. Physical out-of-support density requests
return zero; malformed inputs and noninvertible endpoints return NaN. The raw
KNO selectors in this module remain unqualified by this package. Moving nuclear
hits need a three-dimensional boost/azimuth projection; finite bins, full-total
flags, nuclear folds and complete tune closure remain separate work.
