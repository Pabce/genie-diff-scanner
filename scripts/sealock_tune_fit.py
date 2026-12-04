#!/usr/bin/env python3
"""Fits of the 250 Sealock C12 electron points through the tune interface (GEM21_11a, genie_diff_scanner.observables.lepton).

descent        The early prepared benchmark's fit, step for step (scripts/benchmark_sealock_fit.py): its eight
               controls under their tune names, its start, objective (mean squared residual over the random
               errors), coordinate scales, domain and backtracking descent.
gauss-newton   The controls of config/xml-fit-all-supported.json that the tune interface can fit, by projected
               Gauss-Newton with the trust-region controller, box bounds, Wcut cap and KNO arithmetic domain of
               scripts/run_all_xml_fit.py (genie_diff_scanner.inference). PDF-Q2min is fitted on its branch above 0.8 GeV^2
               and starts at 0.80001, the nominal prediction (docs/dev/ALL_XML_FIT.md). A coordinate held at a bound
               by the gradient is left out of the step. A trial is a value; the Jacobian is computed once a
               trial is accepted. The prediction steps in Wcut (inference/wcut_intervals.py): a step is kept
               inside the smooth interval it starts in. Far from the minimum one that would leave it is tried
               as it is first; once such a step is refused, or lowers chi2 by less than --crossing-gain,
               every step is stopped at the interval's end, where the neighbouring interval is evaluated
               directly and entered only if chi2 is lower there; otherwise Wcut stays at the end and the
               other controls move. With --recross a step stopped at the interval's end that still lowered
               chi2 by --crossing-gain or more sends the next step across the intervals again (an interval is
               0.1 to 1 MeV of Wcut, so the neighbour test alone moves Wcut that much every second step).
               Stops when chi2 fell by less than --chi2-tolerance of
               itself over three accepted steps inside one interval with the projected gradient below
               --gradient-tolerance, or at --steps. Starts at nominal, or at the values of --start (other tune
               parameters given there are held).

Every accepted step is saved in --out (history.json, checkpoint.npz); the same command continues from the last
one, and --budget ends a run cleanly between steps. When the fit stops the final products are written:
predictions.npz, weighted-residual-jacobian.npy, fit-quality.json (scripts/fit_quality.py) and summary.json.
No priors; diagonal random errors; summary.json says whether the stopping rule was met. Run under scripts/memguard.py.
"""
import argparse
import json
import resource
import sys
import time
from pathlib import Path

import jax
jax.config.update("jax_enable_x64", True)
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from fit_quality import report as quality_report  # noqa: E402
from genie_diff_scanner.observables import lepton  # noqa: E402

TUNE, PROBE, TARGET = "GEM21_11a_00_000", 11, 1000060120
COMPONENTS = ("QEL-EM", "MEC-EM", "RES-EM", "DIS-EM")
# scripts/benchmark_sealock_fit.py: c12.INITIAL_FIT, NOMINAL and SCALES
EIGHT = ("DIS-EM-XSecScale", "NRB-EM-XSecScale", "RES-EM-XSecScale", "RES-Mv", "RES-Omega", "Wcut", "QEL-EM-XSecScale", "MEC-EM-XSecScale")
EIGHT_NOMINAL = np.array([1., 1., 1., .84, 1.05, 1.7, 1., 1.])
EIGHT_SCALES = np.array([.1, .1, .1, .084, .105, .17, .1, .5])
COLUMNS = ("E_GeV", "theta_deg", "omega_GeV", "xsec_nb_sr_GeV", "error_random_nb_sr_GeV")
PDF_FLOOR_START = .80001


def save(path, data):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=1, allow_nan=False) + "\n")
    tmp.replace(path)


def save_arrays(path, **arrays):
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, **arrays)
    tmp.replace(path)


def peak_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1e9 if sys.platform == "darwin" else 1e6)


class Model:
    """The observable with every call timed."""

    def __init__(self, data, convention, accuracy):
        points = lepton.Points.from_energy_transfer(data["E_GeV"], data["theta_deg"], data["omega_GeV"])
        started = time.perf_counter()
        self.observable = lepton.PointSpectrum(TUNE, PROBE, lepton.Target.nucleus(TARGET), points, convention=convention, accuracy=accuracy)
        self.build_seconds = time.perf_counter() - started
        if set(self.observable.channels) != set(COMPONENTS):
            raise ValueError(f"Expected the channels {COMPONENTS}, found {self.observable.channels}")
        self.seconds = {"value": [], "value_and_jacobian": []}

    @staticmethod
    def components(prediction):
        return np.stack([prediction.channels[name] for name in COMPONENTS], axis=1)

    def value(self, parameters):
        started = time.perf_counter()
        prediction = self.observable.value(parameters)
        self.seconds["value"].append(time.perf_counter() - started)
        return prediction

    def both(self, names, parameters):
        started = time.perf_counter()
        prediction, jacobian = self.observable.value_and_jacobian(names, parameters, together=True)
        self.seconds["value_and_jacobian"].append(time.perf_counter() - started)
        return prediction, jacobian


class Run:
    """History and checkpoint of one fit directory."""

    def __init__(self, out):
        self.out = out
        out.mkdir(parents=True, exist_ok=True)
        self.history = json.loads((out / "history.json").read_text()) if (out / "history.json").exists() else []
        self.arrays = dict(np.load(out / "checkpoint.npz")) if (out / "checkpoint.npz").exists() else None
        if bool(self.history) != (self.arrays is not None) or self.history and not np.array_equal(self.history[-1]["z"], self.arrays["z"]):
            raise ValueError(f"{out}: history.json and checkpoint.npz do not belong together")
        self.stop = json.loads((out / "stop.json").read_text()) if (out / "stop.json").exists() else None

    def record(self, item, **arrays):
        # the arrays first: a history that is one step short of its checkpoint is caught on resume, not used
        save_arrays(self.out / "checkpoint.npz", z=np.asarray(item["z"]), **arrays)
        self.history.append(item)
        save(self.out / "history.json", self.history)
        self.arrays = dict(z=np.asarray(item["z"]), **arrays)

    def finished(self, reason, **more):
        self.stop = dict(reason=reason, steps=self.history[-1]["step"], **more)
        save(self.out / "stop.json", self.stop)


def log_run(run, model, started, first):
    with (run.out / "runs.jsonl").open("a") as stream:
        stream.write(json.dumps(dict(wall_seconds=time.perf_counter() - started, peak_rss_gb=peak_gb(), build_seconds=model.build_seconds,
                                     first_call_seconds=first, last_step=run.history[-1]["step"] if run.history else None,
                                     argv=sys.argv[1:])) + "\n")


def quality(data, total, weighted, normals):
    """Per-spectrum chi2 and effective dof; with active constraints, on the directions that keep them fixed."""
    report = quality_report(data, total, weighted)
    if len(normals):
        _, s, vt = np.linalg.svd(np.asarray(normals), full_matrices=True)
        rank = int(np.sum(s > 1e-10 * s[0]))
        unconstrained, report = report, quality_report(data, total, weighted @ vt[rank:].T)
        report["unconstrained_diagnostic"] = unconstrained
    return report


def timing(run):
    def median(key):
        values = [x for item in run.history[1:] for x in np.atleast_1d(item.get(key, []))]
        return float(np.median(values)) if values else None
    runs = [json.loads(line) for line in (run.out / "runs.jsonl").read_text().splitlines()]
    return dict(median_value_and_jacobian_seconds=median("value_and_jacobian_seconds"), median_value_seconds=median("value_seconds"),
                median_step_seconds=median("seconds"), step_seconds_total=float(sum(item["seconds"] for item in run.history[1:])),
                first_value_and_jacobian_seconds=run.history[0]["value_and_jacobian_seconds"],
                build_seconds=[r["build_seconds"] for r in runs], invocations=len(runs),
                peak_rss_gb=max(r["peak_rss_gb"] for r in runs))


# ---------------------------------------------------------------- the early fit, step for step

def descent(a, data, model, run):
    measured, error = data["xsec_nb_sr_GeV"], data["error_random_nb_sr_GeV"]
    physical = lambda z: EIGHT_NOMINAL + EIGHT_SCALES * np.asarray(z)

    def valid(theta):  # prepared_c12.values: finite, non-negative, Wcut inside the prepared domain
        return bool(np.all(np.isfinite(theta)) and np.all(theta >= 0) and theta[3] > 0 and theta[4] > 0 and a.cut_floor < theta[5] < 2.9)

    def loss(z):
        theta = physical(z)
        if not valid(theta):
            return np.nan
        try:
            total = model.value(dict(zip(EIGHT, theta))).total
        except FloatingPointError:
            return np.nan
        return float(np.mean(((total - measured) / error) ** 2))

    def loss_and_gradient(z):
        prediction, jacobian = model.both(EIGHT, dict(zip(EIGHT, physical(z))))
        residual = (prediction.total - measured) / error
        return float(np.mean(residual**2)), 2 * (residual / error) @ jacobian.total / len(residual) * EIGHT_SCALES, prediction, jacobian

    def record(step, z, value, g, seconds, alpha, trials, prediction, jacobian, values):
        run.record(dict(step=step, chi2_per_point=value, z=np.asarray(z).tolist(), theta=physical(z).tolist(), gradient=g.tolist(),
                        gradient_norm=float(np.linalg.norm(g)), seconds=seconds, alpha=alpha, line_search_trials=trials,
                        value_and_jacobian_seconds=model.seconds["value_and_jacobian"][-1], value_seconds=values),
                   components=model.components(prediction), jacobian=jacobian.total, gradient=g)
        print(f"Step {step}: chi2/N={value:.8f}; |gradient|={np.linalg.norm(g):.5g}; {seconds:.2f}s; alpha={alpha}; trials={trials}", flush=True)

    first = None
    if not run.history:
        z = np.zeros(8)
        started = time.perf_counter()
        value, g, prediction, jacobian = loss_and_gradient(z)
        first = time.perf_counter() - started
        save_arrays(run.out / "initial.npz", components=model.components(prediction))
        record(0, z, value, g, first, 0., 0, prediction, jacobian, [])
    z, value, g = run.arrays["z"], run.history[-1]["chi2_per_point"], run.arrays["gradient"]
    reason = "step_budget"
    started = time.perf_counter()
    for step in range(run.history[-1]["step"] + 1, a.steps + 1):
        if time.perf_counter() - started > a.budget:
            return first, None
        t = time.perf_counter()
        alpha, norm2, count = .1, float(g @ g), len(model.seconds["value"])
        for trial in range(30):
            candidate = z - alpha * g
            trial_value = loss(candidate)
            if np.isfinite(trial_value) and trial_value <= value - 1e-4 * alpha * norm2:
                break
            alpha *= .5
        else:
            reason = "line_search_stalled"
            break
        z = candidate
        value, g, prediction, jacobian = loss_and_gradient(z)
        record(step, z, value, g, time.perf_counter() - t, alpha, trial + 1, prediction, jacobian, model.seconds["value"][count:])
    return first, reason


def finish_descent(a, data, run):
    error = data["error_random_nb_sr_GeV"]
    components = run.arrays["components"]
    weighted = run.arrays["jacobian"] * EIGHT_SCALES / error[:, None]
    np.save(run.out / "weighted-residual-jacobian.npy", weighted)
    save_arrays(run.out / "predictions.npz", initial=np.load(run.out / "initial.npz")["components"], final=components,
                **{name: data[name] for name in COLUMNS})
    report = quality(data, components.sum(axis=1), weighted, [])
    save(run.out / "fit-quality.json", report)
    history = run.history
    save(run.out / "summary.json", dict(
        mode="descent", tune=TUNE, convention=a.convention, accuracy=a.accuracy, controls=list(EIGHT), steps=history[-1]["step"],
        stop_reason=run.stop["reason"], convergence_claim=False, cut_floor=a.cut_floor,
        initial_chi2_per_point=history[0]["chi2_per_point"], final_chi2_per_point=history[-1]["chi2_per_point"],
        parameters=dict(zip(EIGHT, history[-1]["theta"])), fit_quality=report["global"], timing=timing(run)))


# ---------------------------------------------------------------- the full fit

def fit_space(observable):
    from genie_diff_scanner.inference.fit_spec import FitSpec
    from genie_diff_scanner.inference.native_kno import NativeKNOConstraints
    from genie_diff_scanner.inference.wcut_intervals import WcutIntervals
    from genie_diff_scanner.observables import c12
    config = json.loads((ROOT / "config/xml-fit-all-supported.json").read_text())
    free, left_out = [], {}
    for item in config["free"]:
        if item["name"] not in observable.parameters:
            left_out[item["name"]] = "not a parameter of the tune interface"
        elif item["name"] not in observable.differentiable:
            left_out[item["name"]] = "no declared derivative"
        else:
            free.append(item)
    spec = FitSpec.from_dict({"free": free})
    # docs/dev/ALL_XML_FIT.md: PDF-Q2min is fitted on its branch above 0.8 GeV^2, where 0.80001 gives the nominal prediction
    bound = spec.bind(c12.replace(c12.Parameters(), "PDF-Q2min", PDF_FLOOR_START))
    names = tuple(item["name"] for item in free)
    centers, scales = np.asarray(bound.centers), np.array([c.scale for c in spec.free])
    nominal = np.array([PDF_FLOOR_START if name == "PDF-Q2min" else observable.parameters[name] for name in names])
    if not np.allclose(centers, nominal, rtol=1e-12, atol=1e-15):
        raise ValueError(f"Nominal values of the two paths differ: {[(n, c, t) for n, c, t in zip(names, centers, nominal) if c != t]}")
    return names, spec, bound, centers, scales, NativeKNOConstraints(bound), WcutIntervals(bound), left_out


def start_point(a, names, centers, observable):
    """The start of the fitted controls and the other parameters of the tune held at given values (--start)."""
    if a.start is None:
        return centers.copy(), {}
    given = json.loads(a.start.read_text())
    given = given.get("parameters", given)
    start = np.array([float(given.get(name, center)) for name, center in zip(names, centers)])
    return start, {name: float(value) for name, value in given.items() if name not in names and name in observable.parameters}


def gauss_newton_fit(a, data, model, run):
    from genie_diff_scanner.inference import gauss_newton, trust_region
    measured, error = data["xsec_nb_sr_GeV"], data["error_random_nb_sr_GeV"]
    names, spec, bound, centers, scales, constraints, intervals, left_out = fit_space(model.observable)
    wcut = intervals.index
    start, fixed = start_point(a, names, centers, model.observable)
    physical = lambda z: {**fixed, **dict(zip(names, centers + scales * np.asarray(z)))}
    space = dict(names=list(names), centers=centers.tolist(), scales=scales.tolist(), left_out=left_out, start=start.tolist(), fixed=fixed)
    if (run.out / "space.json").exists():
        saved = json.loads((run.out / "space.json").read_text())
        if any(saved.get(key, default) != space[key] for key, default in (("names", None), ("start", centers.tolist()), ("fixed", {}))):
            raise ValueError(f"{run.out} was started from another point or with other controls; use a new directory")
    save(run.out / "space.json", dict(space,
                                      lower=[None if not np.isfinite(x) else float(x) for x in constraints.lower],
                                      upper=[None if not np.isfinite(x) else float(x) for x in constraints.upper],
                                      maximum_wcut=constraints.maximum_wcut, wcut_events=len(intervals.events)))

    def evaluate(z):
        prediction, jacobian = model.both(names, physical(z))
        return prediction, (prediction.total - measured) / error, jacobian.total * scales / error[:, None]

    def trial_residual(z):
        """The residual of a value at z, or None with the reason when z is outside the native domain or the fold fails."""
        if not constraints.check(z)["passed"]:
            return None, "outside the native domain"
        try:
            return (model.value(physical(z)).total - measured) / error, None
        except FloatingPointError as exc:
            return None, str(exc)

    def confine(z):
        """Into the native domain and the current smooth interval of Wcut."""
        return constraints.project(intervals.project(constraints.project(z)))

    def record(step, z, prediction, residual, weighted, state, seconds, trials, values, rank, assessment, kind, clipped, tests):
        chi2 = float(residual @ residual)
        gradient = 2 * weighted.T @ residual / len(residual)
        interval = intervals.select(z)
        projected = float(np.linalg.norm(z - confine(z - gradient)))
        run.record(dict(step=step, chi2=chi2, chi2_per_point=chi2 / len(residual), z=np.asarray(z).tolist(), theta=(centers + scales * np.asarray(z)).tolist(),
                        gradient_norm=float(np.linalg.norm(gradient)), projected_gradient_norm=projected, seconds=seconds, trials=trials,
                        value_and_jacobian_seconds=model.seconds["value_and_jacobian"][-1], value_seconds=values, rank=rank,
                        trust=state.to_dict(), assessment=assessment, kind=kind, stopped_at_interval_end=clipped, wcut_interval=list(interval),
                        neighbour_tests=tests, crossing_first=crossing_first),
                   components=model.components(prediction), residual=residual, weighted=weighted)
        print(f"Step {step} ({kind}{', stopped at an interval end' if clipped else ''}): chi2={chi2:.5f}; trials={trials}; radius={state.radius:.4g}; "
              f"|projected gradient|={projected:.3g}; Wcut={intervals.wcut(z):.7f}; {seconds:.1f}s; peak {peak_gb():.2f} GB", flush=True)

    first = None
    crossing_first = True      # try a step that leaves the interval as it is before stopping it at the interval's end
    if not run.history:
        z = intervals.off_events(constraints.project((start - centers) / scales))
        if not constraints.check(z)["passed"]:
            raise ValueError("The start is outside the native domain")
        started = time.perf_counter()
        prediction, residual, weighted = evaluate(z)
        first = time.perf_counter() - started
        save_arrays(run.out / "initial.npz", components=model.components(prediction))
        record(0, z, prediction, residual, weighted, trust_region.State(), first, 0, [], None, None, "start", False, [])
    z, residual, weighted = run.arrays["z"], run.arrays["residual"], run.arrays["weighted"]
    state = trust_region.State.from_dict(run.history[-1]["trust"])
    crossing_first = run.history[-1]["crossing_first"] and not a.stay_inside
    if len(run.history) > 1 and run.history[-1]["kind"] == "gauss_newton_across" and run.history[-2]["chi2"] - run.history[-1]["chi2"] < a.crossing_gain:
        crossing_first = False
    metric = np.ones(len(names))
    reason = "step_budget"
    started = time.perf_counter()
    for step in range(run.history[-1]["step"] + 1, a.steps + 1):
        if time.perf_counter() - started > a.budget:
            return first, None
        t, count, accepted = time.perf_counter(), len(model.seconds["value"]), False
        intervals.select(z)
        chi2_now = float(residual @ residual)
        gradient = weighted.T @ residual
        held = ((z <= constraints.lower + 1e-9) & (gradient > 0)) | ((z >= constraints.upper - 1e-9) & (gradient < 0))
        tests, side = [], intervals.stopped(z, gradient)
        if side and not (a.recross and crossing_first):
            # stopped at an end of the smooth interval: look at the neighbouring interval directly
            best = None
            for point in intervals.neighbours(z, side):
                try:
                    point = constraints.project(point)
                except ValueError:
                    continue
                trial, failure = trial_residual(point)
                value = None if trial is None else float(trial @ trial)
                tests.append(dict(wcut=intervals.wcut(point), chi2=value, failure=failure))
                if value is not None and value < chi2_now * (1 - 1e-12) and (best is None or value < best[0]):
                    best = (value, point)
            if best is not None:
                z = best[1]
                prediction, residual, weighted = evaluate(z)
                record(step, z, prediction, residual, weighted, state, time.perf_counter() - t, len(tests), model.seconds["value"][count:], None, None,
                       "interval_crossing", False, tests)
                continue
            held = held.copy()
            held[wcut] = True       # the neighbour is no better: Wcut stays at the end, the other coordinates move
        for trial in range(20):
            # the step in the box of the bounds, and in that box with Wcut inside its interval
            low, high = np.minimum(constraints.lower - z, 0.), np.maximum(constraints.upper - z, 0.)
            low[held] = high[held] = 0.
            ends = [intervals.scaled(v) - z[wcut] for v in intervals.branches.interval]
            low_in, high_in = low.copy(), high.copy()
            low_in[wcut], high_in[wcut] = min(max(low[wcut], ends[0]), 0.), max(min(high[wcut], ends[1]), 0.)
            within = gauss_newton.solve_in_box(residual, weighted, low_in, high_in, radius=state.radius, damping=state.damping)
            inside = confine(z + within.step)
            leaves, options = False, [("inside", inside, within)]
            if crossing_first:
                across = gauss_newton.solve_in_box(residual, weighted, low, high, radius=state.radius, damping=state.damping)
                beyond = intervals.off_events(constraints.project(z + across.step))
                leaves = not intervals.within(beyond)
                if leaves:
                    options.insert(0, ("crossing", beyond, across))
            stopped = bool(within.step[wcut] != 0 and (within.step[wcut] <= ends[0] or within.step[wcut] >= ends[1]))
            outcome = None
            for kind, candidate, proposal in options:
                actual = candidate - z
                predicted = gauss_newton.predicted_reduction(residual, weighted, actual)
                below = 0 < predicted <= trust_region.prediction_floor(residual)
                trial_r, failure = trial_residual(candidate) if predicted > 0 and not below else (None, None)
                assessment = trust_region.assess(state, residual, weighted, actual, trial_r, metric=metric, step_damping=proposal.damping)
                with (run.out / "trust-trials.jsonl").open("a") as stream:
                    stream.write(json.dumps(dict(step=step, trial=trial + 1, option=kind, assessment=assessment.to_dict(), rank=proposal.rank,
                                                 held=[names[i] for i in np.flatnonzero(held)], failure=failure)) + "\n")
                print(f"  trial {step}/{trial + 1} ({kind}): {assessment.reason}, rho={assessment.rho}, radius={assessment.state.radius:.4g}", flush=True)
                if assessment.accept:
                    outcome = (kind, candidate)
                    break
            if outcome is not None:
                kind, z = outcome
                clipped = kind == "inside" and (leaves or stopped)
                state = assessment.state
                prediction, residual, weighted = evaluate(z)
                gain = chi2_now - float(residual @ residual)
                if clipped or (kind == "crossing" and gain < a.crossing_gain):
                    # a step across was refused, or gained no more than the steps of the prediction it crossed can cost:
                    # from here every step stays inside its interval and Wcut crosses by the neighbour test only
                    crossing_first = False
                if a.recross and clipped and not leaves and gain >= a.crossing_gain:
                    # stopped at the interval's end and still gaining more than a step of the prediction can cost: the
                    # minimum is further on, so the next step is tried across the intervals again (--recross)
                    crossing_first = True
                record(step, z, prediction, residual, weighted, state, time.perf_counter() - t, trial + 1, model.seconds["value"][count:],
                       proposal.rank, assessment.to_dict(), "gauss_newton" if kind == "inside" else "gauss_newton_across", clipped, tests)
                accepted = True
                break
            state = assessment.state        # of the step inside the interval: a refused crossing does not shrink the region
            if below or assessment.reason == "prediction_below_precision":
                reason = "prediction_below_precision"
                break
        if not accepted:
            if reason == "step_budget":
                reason = "trust_region_stalled"
            break
        last = run.history[-3:]
        if (len(run.history) >= 4 and all(item["kind"] == "gauss_newton" and not item["stopped_at_interval_end"] for item in last)
                and run.history[-4]["chi2"] - last[-1]["chi2"] < a.chi2_tolerance * last[-1]["chi2"]
                and last[-1]["projected_gradient_norm"] < a.gradient_tolerance):
            reason = (f"converged: chi2 fell by less than {a.chi2_tolerance:g} of itself over three accepted steps inside one Wcut interval "
                      f"and the projected gradient is below {a.gradient_tolerance:g}")
            break
    return first, reason


def finish_gauss_newton(a, data, model, run):
    names, spec, bound, centers, scales, constraints, intervals, left_out = fit_space(model.observable)
    z, weighted, residual, components = run.arrays["z"], run.arrays["weighted"], run.arrays["residual"], run.arrays["components"]
    values = centers + scales * z
    np.save(run.out / "weighted-residual-jacobian.npy", weighted)
    save_arrays(run.out / "predictions.npz", initial=np.load(run.out / "initial.npz")["components"], final=components,
                **{name: data[name] for name in COLUMNS})
    active, normals = [], []
    for i, c in enumerate(spec.free):
        for label, limit in (("lower", constraints.lower[i]), ("upper", constraints.upper[i])):
            if np.isfinite(limit) and abs(z[i] - limit) < 1e-7:
                active.append(dict(name=c.name, bound=label, value=float(values[i])))
                normals.append(np.eye(len(z))[i])
    domain = constraints.active(z)  # the Wcut cap is listed here and as a bound; the rank of the normals counts it once
    normals.extend(np.array(x["normal"]) for x in domain)
    interval = intervals.select(z)
    side = intervals.stopped(z, weighted.T @ residual)
    branch = None
    if side:
        # Wcut held at the end of its smooth interval by the gradient: a constraint of the native spline, not a prior
        branch = dict(name="Wcut smooth interval", end="lower" if side < 0 else "upper", value=float(values[intervals.index]), interval=list(interval),
                      neighbour_tests=run.history[-1].get("neighbour_tests", []))
        normals.append(np.eye(len(z))[intervals.index])
    report = quality(data, components.sum(axis=1), weighted, normals)
    report.update(checked_active_bounds=active, checked_active_constraints=domain + ([branch] if branch else []))
    save(run.out / "fit-quality.json", report)
    history = run.history
    kinds = [item["kind"] for item in history[1:]]
    save(run.out / "summary.json", dict(
        mode="gauss-newton", tune=TUNE, convention=a.convention, accuracy=a.accuracy, controls=list(names), left_out=left_out,
        start="nominal" if a.start is None else str(a.start), held_at_given_values=json.loads((run.out / "space.json").read_text()).get("fixed", {}),
        steps=history[-1]["step"], stop_reason=run.stop["reason"], convergence_claim=run.stop["reason"].startswith("converged"),
        step_kinds={kind: kinds.count(kind) for kind in sorted(set(kinds))},
        steps_stopped_at_an_interval_end=sum(item["stopped_at_interval_end"] for item in history[1:]), trust_state=history[-1]["trust"],
        initial_chi2=history[0]["chi2"], final_chi2=history[-1]["chi2"], initial_chi2_per_point=history[0]["chi2_per_point"],
        final_chi2_per_point=history[-1]["chi2_per_point"], gradient_norm=history[-1]["gradient_norm"],
        projected_gradient_norm=history[-1]["projected_gradient_norm"], parameters=dict(zip(names, values.tolist())),
        active_bounds=active, active_constraints=domain, active_wcut_interval=branch, wcut_interval=list(interval),
        native_compatibility=constraints.check(z), fit_quality=report["global"],
        per_spectrum={e: {k: q[k] for k in ("points", "chi2", "effective_dof", "chi2_per_effective_dof")} for e, q in report["spectra"].items()},
        timing=timing(run)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["descent", "gauss-newton"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--data", type=Path, default=ROOT / "out/student-presentation-2026-10-28/sealock-points.csv")
    ap.add_argument("--convention", choices=["raw", "event"], default="raw")
    ap.add_argument("--accuracy", type=float, default=1e-2)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--budget", type=float, default=3000., help="seconds after which no new step is started")
    ap.add_argument("--start", type=Path, help="gauss-newton: JSON of parameter values (or with a 'parameters' entry) to start from; "
                    "values of tune parameters that are not fitted are held")
    ap.add_argument("--chi2-tolerance", type=float, default=1e-6, help="gauss-newton: relative fall of chi2 over three steps that ends the fit")
    ap.add_argument("--gradient-tolerance", type=float, default=1e-3, help="gauss-newton: projected gradient of chi2/N in scaled coordinates that ends the fit")
    ap.add_argument("--crossing-gain", type=float, default=2., help="gauss-newton: fall of chi2 below which a step that left its Wcut interval "
                    "ends the taking of such steps (the steps of the prediction it crosses cost up to about 0.7 each)")
    ap.add_argument("--stay-inside", action="store_true", help="gauss-newton: keep every step inside its Wcut interval from the first")
    ap.add_argument("--recross", action="store_true", help="gauss-newton: after a step stopped at an interval end that lowered chi2 by "
                    "--crossing-gain or more (no step across refused in it), try the next step across the intervals again instead "
                    "of the neighbour test")
    ap.add_argument("--cut-floor", type=float, help="descent: the early prepared plan's lowest Wcut (its preparation.json)")
    a = ap.parse_args()
    if a.mode == "descent" and a.cut_floor is None:
        ap.error("descent needs --cut-floor")
    table = np.loadtxt(a.data, delimiter=",", skiprows=1, usecols=(0, 1, 2, 3, 4))
    data = dict(zip(COLUMNS, table.T))
    if len(table) != 250 or not np.isfinite(table).all() or not np.all(data["error_random_nb_sr_GeV"] > 0):
        raise ValueError("Expected 250 points with positive random errors")
    run = Run(a.out)
    started = time.perf_counter()
    model = Model(data, a.convention, a.accuracy)
    print(f"Built {TUNE} {a.convention} at accuracy {a.accuracy} in {model.build_seconds:.1f} s; "
          f"{'resuming after step ' + str(run.history[-1]['step']) if run.history else 'new fit'}", flush=True)
    first = None
    if run.stop is None:
        first, reason = (descent if a.mode == "descent" else gauss_newton_fit)(a, data, model, run)
        log_run(run, model, started, first)
        if reason is None:
            print(f"Time budget reached after step {run.history[-1]['step']}; run the same command to continue", flush=True)
            return
        run.finished(reason)
    if a.mode == "descent":
        finish_descent(a, data, run)
    else:
        finish_gauss_newton(a, data, model, run)
    print(f"Stopped after step {run.stop['steps']}: {run.stop['reason']}; peak {peak_gb():.2f} GB", flush=True)


if __name__ == "__main__":
    main()
