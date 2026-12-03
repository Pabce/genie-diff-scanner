# Full-heading campaign 3, 4 and 5

Status corrected 2026-11-15: original heading **4 remains complete; heading 5
is reopened** for the native empty-histogram accepted-state law. The
[current ledger and correction](PORT_HEADING_STATUS.md) now count **7/22**.
The 2026-11-13 evidence below is retained for its tested nonempty-histogram
domains; its broader full-heading acceptance is superseded. Heading 3 remains
open for the user-deferred real EvtLib asset. No new whole nominal or full-XML
tune is qualified.

The [frozen contract](../../audit/heading-closure-3-4-5-2026-11-12/contract.json)
defines acceptance, ownership and bounded shared-compute units. GENIE
`b230cbdd6b35bedcd0725cd0962a9ff57d58d695` and the independent scanner remain
read-only. C12 and the four bounded GVLE profiles remain regression anchors.

## 3. Reference builds and external assets

The [asset census](../../audit/heading-closure-3-4-5-2026-11-12/heading03-builds-assets/resolved-asset-census.json)
contains 11,610 resolved-source occurrences across 86 tunes, with 136 unique
bindings. These are configuration occurrences, not runtime activity claims.
The [portable manifest](../../audit/heading-closure-3-4-5-2026-11-12/heading03-builds-assets/portable-manifest.json)
identifies 156 supplied files by explicit relocatable root, relative path,
exact hash, size, role, loader and source contract. It contains metadata only.
The [availability matrix](../../audit/heading-closure-3-4-5-2026-11-12/heading03-builds-assets/asset-availability.json)
retains missing and defective dependencies separately.

All 120 configured tensor bindings were examined with the actual C++ formatted
reader. There are 114 complete tables, three exact-hash C12 QE zero-tail
compatibility cases, two native parser failures before component initialization,
and one absent H1 helper table. The current SuSAv2 QE source routes A<=4 to
C12 before requesting its tensor. The two broken weak FullAll tables are rejected;
uninitialized native components cannot serve as physics reference values.
Each usable tensor has native comparisons for 49 coordinates and five components.

The four selected LHAPDF6 member-zero assets passed interpolation and continuation
comparisons, including low x, low/high Q² and coupled branches. Native scalar
positivity and GENIE's vector route remain distinct. Ordinary derivative tests
use two finite-difference steps inside a single interpolation cell; threshold
knots are not silently treated as differentiable.
The public `evaluate`/`xfx_q2` APIs preserve scalar positivity. The explicit
`evaluate_raw`/`all_pdfs` APIs expose the native unclamped vector route; all four
assets passed fresh public and vector derivative comparisons using sealed native
observations. Independent review also tightened malformed manifest-container
rejection; the 26 related contract checks pass.

The checksum-pinned LHAPDF5 5.9.1 source and GRV98nlo grid were recovered from
Debian's upstream-source archive and built in an isolated local prefix. The LO
and NLO member-zero grids passed 90 native value vectors and two-step coordinate
derivatives. Their log-bilinear interpolation is separate from GENIE GRV98LO's
ROOT triangulation. The legacy wrapper does not activate its GRV member-selection
call: a member-one request returned member-zero vectors. The portable reader
rejects nonzero members. It also rejects the upper-Q² region where the native
backend terminates despite its wider declared public limits.
The separate GENIE GRV98LO reader passed a fresh 113-vector linked-native audit
of ROOT interpolation, clamps, heavy-flavour zeros and two-step derivatives.
Its packaged ROOT connectivity now has a separate manifest identity; sharing
coefficient bytes does not make the two GRV interpolation laws interchangeable.

Both particle catalogues match all native inclusive fields (3,934 and 3,936
records). Deuterium suppression, both tau suppression splines and both Fermi
tables have linked-native loader/boundary evidence. Dark-sector masses added by
XML remain live model inputs; they are not frozen into particle-table snapshots.
The earlier spectral and twelve-channel photon qualifications were reused with
verified identities and explicit source bridges. New immutable-byte entrypoints
produce exactly the same arrays; interpolation and numerical definitions are
AST-identical to the accepted versions.
The current tensor byte reader has separately replayed all 117 usable native
observations, with both native-invalid files rejected and the missing H1 helper
retained as an explicit source disposition.

`AssetManifest.read_verified` requires explicit roots and returns the same bytes
that were hashed. Diagnostic assets require explicit selection. Constructor
inputs use `(consumer, key)` identities; stale state or derivatives through a
frozen constructor snapshot fail. A manifest is an identity contract, not a
replacement for a live builder or a physics qualification.

The [HEDIS cache observation](../../audit/heading-closure-3-4-5-2026-11-12/heading03-builds-assets/hedis-cache-validation.json)
confirms that an existing native singleton ignores changes to all 23 construction
inputs. Native metadata rounds values and compares floating inputs with a
tolerance; neither that comparison nor a tune-named directory is sufficient
portable cache identity. Per-profile manifests bind all 23 exact inputs, table
hashes and the actual midpoint axes. The standalone snapshot entrypoint reads
axes from verified metadata and checks their counts against NGridX/NGridQ2.

All four pinned 400x400 GHE19 profiles have completed construction and their
[native interpolation matrices](../../audit/heading-closure-3-4-5-2026-11-12/heading03-builds-assets/hedis-nominal-matrix.json):
128 tables each for a, b and d, and 120 for c, totaling 504 nominal tables.
In profile c, finite differences of large flat SF values
encounter cancellation: 256 tested columns exceed the original fixed FD gate.
The original failed receipt remains. Independent native cell-corner evaluations
verify the mathematical bilinear derivatives; the revised matrix explicitly
records estimated floating-point allowances and counts the limited FD columns.
The [independent review](../../audit/heading-closure-3-4-5-2026-11-12/heading04-standalone/heading03-hedis-roundoff-review-v1.json)
accepts that derivative disposition on the reviewed cells, without extending it
to SF construction or whole-tune gradients.

The [recipe index](../../audit/heading-closure-3-4-5-2026-11-12/heading03-builds-assets/ASSET_RECIPES.md)
links the acquisition, build, resume and validation entrypoints. The latest
asset receipt audit verifies 95 successful units and retains nine failed
attempts, with no changed outputs or unresolved input identities. Exact archived
source identities are distinguished from replay evidence for current code.
The [final independent asset review](../../audit/heading-closure-3-4-5-2026-11-12/heading04-standalone/heading03-independent-final-review.json)
verified all four profile manifests and all 504 table comparison seals. Root
regressions for C12, bounded GVLE and composition/flux passed with actual imported
source identities and no native GENIE/ROOT modules loaded. Earlier APFEL 16x16/32x32
profiles remain diagnostics; the selected native tunes request 400x400 grids.
The real EvtLib ROOT asset is **open and user-deferred**: the user has no such
file and requested discussion after the other work. Synthetic graphs do not
close that requirement. On 2026-11-13 the user explicitly chose to keep it
pending and move on to other original headings. The [current heading status and
resumption criteria](PORT_HEADING_STATUS.md) record that decision; the frozen
contract and accepted count remain unchanged.

## 4. Common standalone interfaces

The [independent acceptance](../../audit/heading-closure-3-4-5-2026-11-12/heading04-standalone/root-acceptance.json)
closes this original heading under the frozen contract. The inventory reconciles
55 native classes, 110 source/header identities, 127 declared manifests and 33
typed native-coordinate charts, with no identified missing common adapter for
an existing in-scope pure implementation. Six source dispositions remain explicit.

The [interface guide](HEADING04_STANDALONE.md) documents measures, resolved
consumer identities and separate value/gradient failures for full, selected and
empty Jacobians, JVPs and VJPs. Nested and zero-coefficient components retain
required checks. Historical source recovery accounts for all 821 declared inputs,
including 71 exact archived versions. Current point/integral/operator/legacy
replays passed 108 tests; the unchanged independent C12/composition checks passed
48. Relocated-asset portability passed without native GENIE/ROOT access.

During the independent LocalFGM review, two follow-up interface gaps were found:
source-required validation of supplied inactive MB controls, and the source-defined
removal-energy fallback when no same-charge registry entry exists. Both fixes passed the
[independent retention review](../../audit/heading-closure-3-4-5-2026-11-12/heading04-standalone/root-retention-v1.json),
including the current 28-test legacy replay and a source bridge for unaffected
interfaces. The original acceptance and the one-ULP fixture failure stay immutable.

A second [retention review](../../audit/heading-closure-3-4-5-2026-11-12/heading04-standalone/root-signed-retention-v1.json)
verifies the common interface for a negative constant binding-service fallback.
The MB shape controls become active on that source branch, with two-step
derivative checks and no fabricated removal XML leaf. The original weaker rule
failed the unchanged value tolerance and is retained. Linked H3 qualification
and raw zero-offset boundary checks remain part of heading 5.

The inventory explicitly retains 31 families' unfinished physics, native-state
or cache coverage under their original headings. This interface acceptance
does not promote those domains, the real EvtLib asset, LocalFGM full-fold
convergence or any whole tune.

## 5. LocalFGM nuclear QE

The [LocalFGM requirement matrix](../../audit/heading-closure-3-4-5-2026-11-12/heading05-localfgm/acceptance-matrix.md)
and [gate readback](../../audit/heading-closure-3-4-5-2026-11-12/heading05-localfgm/review_gates.py)
track the whole heading. The [root acceptance](../../audit/heading-closure-3-4-5-2026-11-12/heading05-localfgm/root-acceptance.json)
recorded acceptance of all five frozen requirements on 2026-11-13; that full-heading
claim is now superseded by the empty-histogram correction above. All 3,128 finest
radii and all 12 native derivative pairs are complete. The complete
joint value reproduces the four retained campaigns within `2.822e-8` relative;
their 38,983.571121 seconds of prior work are reused. The nominal continuous
R0 boundary agrees with the independent native composition within `1.848e-7`
relative. Its tiny derivative has a separate relative gate; the old finite-rule
tail estimates remain explicit diagnostics.

The Maxwell–Boltzmann replacement implements the normalized law actually
accepted by GENIE's rejection sampler, including saturation, signed proposal
intervals, zero-width limits and invalid/nonterminating cases. The positive
and signed retained branches and ordinary branch pass their stronger rule
comparisons and native checks. Ordinary MB uses the exact saved endpoint for
its separate R0 comparison; direct r6/r8 slopes differ by `2.97e-8` relative.
Earlier underrefined rules remain archived.

An empty same-charge removal map can yield a signed binding-service result.
The H3 fallback is passed unchanged, while actual registry entries retain
GENIE's clamp. Linked native H3 ordinary and retained-MB values agree within
`1e-14`; the shape derivatives pass two represented native finite-difference
steps. Constant negative ForcePositive sampling remains invalid. These service
values do not create new XML fit coordinates.

The clipped Ar40 vertex law retains GENIE's live rejection height and roots.
An independent plateau-plus-endpoint identity showed that the original
nonmonotone R0 refinement came from the radial mean. Splitting at the exact
final-species Pauli/recoil transition gives production r12/r20 differences of
`5.56e-14` in value and `2.45e-12` in the R0 derivative. The checked derivative,
JVP/VJP and two finite differences pass; the derivative matches independent
composition within `1.29e-13`. The failed unsplit sequence remains evidence.

Source snapshots and exact historical-byte archives keep earlier calculations
reproducible. One positive-MB result finished before its wrapper was interrupted;
it was recovered from matching inputs, atomic output and native comparison,
without recreating a receipt. Resource accounting retains its measured worker
lower bound separately from unknown wrapper elapsed time. All seven numerical/source gate groups and all five frozen requirements pass.
The fresh r2 active-R0 finite stencils pass their scaled gate; their relative
truncation errors are `1.64e-5` and `1.80e-5`. The separate reused strong native
continuous-boundary proof passes the strict relative gate at `1.935e-7`. These
are distinct pieces of evidence. The [portable evidence guide](../../audit/heading-closure-3-4-5-2026-11-12/heading05-localfgm/PORTABLE_EVIDENCE.md)
describes exact archive restoration; an isolated fresh-tree readback reproduced
the acceptance JSON byte for byte.
