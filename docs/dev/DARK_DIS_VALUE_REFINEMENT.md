# Dark-DIS full-support value refinement

The explicitly overlaid GDM18 Velocity0 C12 proton u-valence profile at 20 GeV
passes the selected 3e-6 empirical value-refinement gate in both quadrature
axes at the common q12/x12 rule. The value is 0.0016560019687998256 GeV^-2
per selected C12 row, including the proton multiplicity Z=6 once.

| Q2 / x orders | Nonzero nodes | Value, GeV^-2 |
| --- | ---: | ---: |
| 4 / 4 | 10732 | 0.0016559668907104525 |
| 8 / 8 | 42968 | 0.0016560016314294504 |
| 12 / 8 | 64480 | 0.0016560020258645255 |
| 8 / 12 | 64452 | 0.0016560017123402244 |
| 12 / 12 | 96720 | 0.0016560019687998256 |

At the common fine rule, the relative Q2-axis change is 1.549e-7 and the
x-axis change is -3.446e-8; the joint 8-to12 change is 2.038e-7. The earlier
q4-to8 failure remains recorded. These changes are empirical numerical
diagnostics, not rigorous error or model-uncertainty bounds.

The independent readback checks every retained node against lab-frame massive
kinematics, preserves all exact zero-weight panels, reconstructs weighted sums
with math.fsum, and checks the unchanged evaluator and its parameter, PDF,
constant and options bindings. All value statuses are valid or physical zero.
All raw gradient markers remain 7 (UNQUALIFIED), and no derivatives were run.

These stronger rules are pure-only. The previously accepted complete-domain
q2/x2 and q4/x4 native comparisons anchor the density implementation; no new
fine-grid native calculation or default adaptive Integral completion is claimed.
The selected fixture explicitly writes local registry parameters. Its overlay
variation contract must remain distinct from the unmodified native XML source
and alias map. The full 16-row sum, parameter gradients and full tunes remain
unqualified.

Evidence: [root acceptance](../../audit/continuous-campaign-2026-11-02/dark-dis-refinement-review/acceptance.json),
[independent joint readback](../../audit/continuous-campaign-2026-11-02/dark-dis-refinement-review/stage5-result.json),
[earlier native baseline](DARK_DIS_OWNING_VALUE_PILOT.md).

The [native-default parameter map](DARK_DIS_PARAMETER_MAP.md) now verifies 26 shared XML origins for the 28 interface consumers, separately from the accepted 28-local-override profile. This mapping adds no native-default value or derivative qualification.
