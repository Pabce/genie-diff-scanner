# Weekend implementation handoff

Paste the instruction block below into a new thread with `genie-diff-scanner` attached,
using the desired Ultra reasoning setting. The model setting is selected in
the client; this document does not change or claim to have changed it.

```text
Implement the complete inclusive GENIE port in /Users/pbarham/opt/diff-xsec.
Read AGENTS.md, docs/dev/FULL_GENIE_PORT_PLAN.md, docs/VALIDATION.md and the planning
inventory at audit/full-port-plan-2026-10-31/ before changing physics. The plan
is authorized: execute it rather than returning another plan.

Use subagents for independent packages. The user explicitly authorizes expanded
parallel delegation: there is no project-imposed three-subagent cap. Keep one
root integrator and use as many subagents as the runtime supports and independent
ready packages justify, including additional validation/review agents. Respect
the runtime's enforced limit; schedule further agents in waves when necessary.
Give agents isolated worktrees or explicitly disjoint files; root owns shared
interfaces, integration and the heavy-compute resource lock. Review each port
against native GENIE, not just its own tests. Do not change subagent model settings
unless necessary and supported by the current client/instructions.

Scope is all inclusive-scattering models/tunes in a pinned GENIE inventory, not
only the present 36-control C12 branch. Include electron/positron and all supported
neutrino/antineutrino currents, flavors and targets, plus the inventoried optional
high-energy/exotic scattering families. Native placeholders, total-only providers
and genuinely out-of-scope event/decay/transport code need explicit dispositions.
Preserve the phase-one XML-configurable boundary: optional XML reads count;
internal-only microscopic knobs stay phase two. An XML parameter that changes
table construction cannot be silently frozen or assigned a zero derivative.

Keep GENIE and genie-xsec-scan read-only. The GENIE reference is initially
/Users/pbarham/opt/genie-dev at b230cbdd6b35bedcd0725cd0962a9ff57d58d695 plus relevant
working-file/runtime/asset hashes; verify the live state before using it. Put new
native development adapters in genie-diff-scanner/reference. Production predictions and
derivatives must run without GENIE/ROOT callbacks. Do not port sampling defects
as physics, invent missing formulas, silently smooth cuts, or modify GENIE to
make a comparison pass. Retain existing compatibility restrictions, applying
them to their correct reference profiles rather than globally.

Stay local. No cloud/GPU/remote execution, publication or dataset expansion is
needed. Preserve existing unrelated work and scientific artifacts. Heavy jobs
must report periodic meaningful progress and save atomic identity-verified
checkpoints. Resume completed valid work rather than restarting it. Do not run
several multiworker benchmarks concurrently. Keep native globals/caches isolated
when changing configurations. Use bounded pilots before costly campaigns.

Start with P00/P01 and Wave A in the plan. Create a machine-readable capability,
parameter and tune ledger plus a durable task queue/resume note. Establish the
generic native oracle, shared contracts, form-factor/free-target kernels and
general nuclear measures. Integrate the first vertical slices, then continuously
dispatch the remaining ready packages. Blocked packages retain an exact reason
and next action while other work proceeds.

Each promoted capability requires configuration closure, independent native
values, relevant integrals/measures, all active XML gradients, boundary/domain
checks, standalone execution and declared qualification ranges. Preserve all
36 current C12 fit controls, existing gates and the independent reference path.
Do not confuse source discovery, implementation, nominal equivalence, full XML
variation, tune closure or performance qualification. No blanket zero gradients
for unsupported dependencies. Complete totals require every requested component.

Continue toward the full plan as resources and tool limits permit, keeping
family-scoped commits, task state and source-locked evidence. A weekend is a work
window, not permission to weaken checks or claim unearned completeness. At the
end, report qualified models/tunes/parameter domains, measured runtime, unresolved
blockers and the exact next task. Link artifacts; no need for a new long fit.
```

## Starting receipts

- Planning baseline: `genie-diff-scanner` commit `9b2c480`; later planning commits are
  documentation/inventory only. Verify the actual HEAD in the new thread.
- Existing physics baseline: [round-five report](PERFORMANCE_ROUND5.md), with
  253 passing tests in its saved receipt. That is a historical validated baseline,
  not a claim that tests were rerun during planning.
- Current fit: four C12 spectra, 250 points, 36 XML controls, local x64 CPU.
  Fresh full prediction/Jacobian median 2.399 s on the measured six-worker setup;
  benchmark new workloads rather than extrapolating this number.
- Generic configuration exporter: `scripts/export_parameter_catalogue.py`,
  `reference/export_genie_catalogue.cxx`, `src/genie_diff_scanner/parameters/catalogue.py`.
  It resolves configuration; concrete runtime activity still needs the new oracle.
- Native development adapters and existing checks: `reference/`,
  `scripts/validate_*.py`, `scripts/check_all_xml_*.py`, and the `audit/` receipts.
- Planning snapshot: [inventory and limitations](../../audit/full-port-plan-2026-10-31/README.md).

Do not interpret this handoff as a running background job or a guarantee that a
thread will remain active unattended. Costly scientific jobs must have their own
progress/checkpoint/resume behavior, and task state must survive thread handoffs.
