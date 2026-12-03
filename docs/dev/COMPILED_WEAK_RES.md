# Checked free weak resonance

The common compiler exposes `genie::ReinSehgalRESPXSec/NoPauliBlock` and the retained Berger–Sehgal free-hit profiles. The stationary `d2Sigma_dW_dQ2` takes `[energy_GeV, W_GeV, Q2_GeV2]` and returns GeV⁻⁵ per free nucleon. The deterministic `resonance_total` takes `[energy_GeV]` and returns GeV⁻² per free nucleon. Each instance has one explicit current, beam, free-hit species and resonance. A free-neutron example uses `Interaction(14, Current.CC, Target(2112,1,0,'nucleon'), 'RES', 2112, 'resonance:0')`.

The manifest binds the exact native factory configuration, helicity provider and free integrator identity. The public total integrates the unchanged pure density with live kinematic bounds. It has a separate runtime from the owning native adaptive integral and its cache paths. The BRS variants preserve the resolved MiniBooNE, Sarita–Schwinger Type I and Type II, or explicit Dipole form factors. The Dipole recipe requires the four literal false selectors `minibooneGA`, `minibooneGV`, `GASaritaSchwinger`, and `GVSaritaSchwinger`. The diagnostic completed KLN configuration has a separate native factory and is excluded.

| Profile | Checked observables and interactions |
| --- | --- |
| RS | Muon CC and NC densities and totals, both signed tau CC densities, and one antitau CC total |
| BRS MiniBooNE | Muon CC and NC densities and totals |
| BRS Type I, Type II, and explicit Dipole | One muon CC density and one total for each variant |

The signed RS charged-current tau manifests specify the original native reduction data and exact SHA-256. Provide a local copy at the declared path or resolve it with `compile_weak_res(..., asset_root=...)`. The two signed tables remain distinct. The adapter does not discover files in a GENIE installation. It retains the unchanged native spline and zero-neighbor semantics. BRS applies its own finite-mass charged-current construction without an RS tau factor.

All represented continuous XML controls are explicit. The runtime parameter dictionary includes all three normalization-width controls. For one resonance, the selected width and the general cap width can affect its value. A width affecting neither is structurally inactive and cannot be selected for differentiation. Current-specific scale and weak coupling controls belong to their named owners. The BW normalization retains the native Simpson count only as a discrete dimension. All endpoints, nodes, weights and normalization values remain live. Stale counts report unsupported. Count transitions and moving nodes on either pion branch point block ordinary derivatives. The native BRS massive angular endpoints remain unsupported.

Checked derivative availability is restricted to the 17 exact retained manifest, interaction, nominal-vector and row combinations. The raw API exposes finite off-anchor results with unqualified status. It retains separate invalid, unsupported, nonconverged, physical-zero and undefined-derivative markers. The checked totals compare orders 48×48 and 80×80 with the retained value and derivative refinement gates. Jacobian, JVP and VJP follow the selected XML coordinate order. VJP contracts the selected forward Jacobian with the cotangent. The two RS tau density anchors use retained native values and standalone AD as references. The other 15 have two-step native XML finite differences.

The checked scope excludes W-bin derivatives, nuclear folding, MK resonance and nonresonant amplitudes, cached or stochastic integration contexts, and full-tune composition. [Existing weak RES evidence](WEAK_RES_PORT.md) · [Adapter qualification plan](../../audit/full-port-execution-2026-11-09/compiled-weak-res-v1/PLAN.md)

All 17 anchor cases passed. Saved-only verification covered 396 native finite-difference comparisons and both retained signed-tau AD arrays. [Qualification report](../../audit/continuous-campaign-2026-11-09/resonance-photon-dark-tranche/weak-res/REPORT.md)
