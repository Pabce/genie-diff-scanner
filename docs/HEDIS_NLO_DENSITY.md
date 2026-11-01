# Live HEDIS NLO channel density

`models/hedis_nlo_xsec.py` composes the live LO quark tables and massless NLO
nucleon tables into the native stationary HEDIS channel density. All seventeen
continuous XML controls remain explicit inputs. The module is developing raw
code; it supplies no derivative, observable, total or complete-tune certificate.

Native HEDIS sums the signed LO channel structure functions before contracting
and clipping the nucleon response. For a positive channel contraction and a
positive nucleon LO contraction, it applies the positive nucleon NLO/LO ratio.
A zero nucleon denominator leaves the positive channel unchanged. The same
propagator, species multiplicity, kinematic cuts and optional lepton-mass terms
then give the density in GeV^-4 per target, in dx dQ². It does not identify each
NLO structure-function component with a separate quark event channel.

LO table generation uses the explicit PDF quark masses and global PDF-domain
clamping. The multiblock implementation requires the loader's common x/flavor
axes and touching, ordered Q² intervals; at a shared boundary it selects the
upper block. NLO generation instead preserves its separately declared strict
PDF-domain policy. Required failed table construction remains a failure even
when the requested kinematic point lies outside physical support.

The completed nominal pilot rebuilds all tables inside the pure graph and
compares360 preserved native CSMS/HERA densities: CC/NC, proton/neutron and
neutrino/antineutrino, with three points per quark channel at E=10000GeV on
deuterium. Mass terms are disabled in this fixture. The largest scaled density
difference is3.551e-15; all physical-zero masks agree. The supplied native quark
structure functions also agree within6.597e-15. This pilot uses literal binary32
NLO storage and full-precision table serialization; its NLO gradients remain
explicitly undefined. It creates no new native samples.

Three focused tests cover signed SF sums, the zero-denominator branch and
failure-status propagation. Independent source review is recorded in
`review-hedis-nlo-xsec/source-review.json`. The two queued preflight launches
were stopped before scientific work to correct driver field/selector names;
their scripts and stop records remain saved. All360 scientific comparisons are
in `hedis/NLO-density-pilot-v3`.

A separate native HEDIS observer links the reviewed continuous APFEL archive.
Its source differs from the original observer only in the cache namespace and
advertised numerical-policy strings. The native HEDIS class sources are still
included unchanged. Build and independent source-bridge evidence are retained
under `hedis/continuous-density-reference-build-v1` and
`review-hedis-continuous-density-reference`. Continuous value/refinement, XML
finite differences and isolated execution remain unfinished qualification work.
