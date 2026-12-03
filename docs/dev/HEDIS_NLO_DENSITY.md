# Live HEDIS NLO channel density

`models/hedis_nlo_xsec.py` composes live LO quark tables and massless NLO nucleon
tables into the native stationary channel density. All seventeen represented
continuous XML controls remain explicit. The bounded certificates below do not
qualify arbitrary domains, finite observables, totals or complete tunes; the
raw API retains conservative gradient status flags.

Native HEDIS sums signed LO channel structure functions before contracting and
clipping the nucleon response. A positive channel and positive nucleon LO
contraction receive the positive nucleon NLO/LO ratio. A zero nucleon denominator
leaves the positive channel unchanged. Propagator, species count, cuts and
optional lepton-mass terms then give GeV^-4 per target in dx dQ². NLO components
are not treated as independent quark event channels.

LO generation uses explicit PDF quark masses and global PDF-domain clamping.
The multiblock construction requires the loader's common x/flavor axes and
touching ordered Q² intervals; a shared boundary selects the upper block.
NLO preserves its distinct strict PDF-domain policy. Failed required table
construction remains a failure even outside the point's physical support.

The literal nominal pilot rebuilds all tables and compares360 original native
CSMS/HERA densities: all CC/NC, p/n and neutrino/antineutrino profiles, three
points per quark channel, E=10000GeV on deuterium, mass terms disabled. Maximum
scaled difference is3.551e-15 and all zero masks agree. Native quark SF values
agree within6.597e-15. Literal binary32 NLO gradients remain undefined.

The separate continuous4×8 profile covers90 points across all30 CC/NC proton-
neutrino quark channels at E=1e6GeV. Native nominal agreement is4.819e-11.
Coefficient-rule refinement64→128 changes values by at most2.091e-12 and the
seventeen-column scaled Jacobian by6.955e-8. All seventeen represented XML
coordinates pass two native stencil steps:72 fresh configurations,6,480 rows,
maximum scaled error2.051e-6 under the unchanged2e-5 gate. Wmin and some EW
columns are locally zero in these fixtures; they are not globally inactive.

Three focused tests cover signed SF sums, the zero-denominator branch and
failure-status propagation. Four isolated full-graph cases pass eager/JIT,
literal gradient-status and continuous JVP/VJP checks with no native runtime
access. Independent source/reference/result reviews are retained. The owning
seal additionally verifies raw archives, loaded-image hashes and generated
native tables. Completed evidence is in `hedis/massless-nlo-seal-v1/seal.json`
under the full-port audit; earlier queued driver-preflight corrections remain
recorded and did not discard scientific calculations.

The continuous native observer changes only the cache namespace and advertised
numerical-policy strings, and links the separately reviewed continuous APFEL
archive. Native HEDIS class sources remain included unchanged. This certificate
is distinct from the literal rounded map. Finite W–Q² bins, outgoing-lepton
projections, full totals, massive schemes and tune dispatch remain unfinished.
