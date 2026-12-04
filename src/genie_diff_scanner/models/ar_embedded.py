"""Bounded embedded energy refinement for the ordinary AR measure."""
import jax
import jax.numpy as jnp

from ..core.contracts import Status
from . import coherent_ar_domains as domain, coherent_ar_projection as projection
from . import coherent_ar_total_panels as panels

# 7-point Gauss and 15-point Kronrod on [-1,1]. These share seven nodes.
_NODES=(.9914553711208126392,.9491079123427585245,.8648644233597690728,
        .7415311855993944399,.5860872354676911303,.4058451513773971669,.2077849550078984676)
_KRONROD=(.02293532201052922496,.06309209262997855329,.1047900103222501838,
          .1406532597155259187,.1690047266392679028,.1903505780647854099,.2044329400752988924)
_K_CENTER=.2094821410847278280
_GAUSS=(.1294849661688696933,.2797053914892766679,.3818300505051189449)
_G_CENTER=.4179591836734693878


def chart(energy, bounds, **options):
    """Validate and construct the exact energy chart shared by both drivers."""
    e = jnp.asarray(energy)
    valid = jnp.isfinite(e) & (e > 0)
    if bounds is None:
        edges, status = panels.energy_edges(e, **options)
        c0, c1 = -1., 1.
    else:
        bounds = jnp.asarray(bounds)
        if bounds.shape != (4,):
            raise ValueError('Expected El lower/upper and cosine lower/upper')
        el0, el1, c0, c1 = bounds
        valid &= jnp.all(jnp.isfinite(bounds)) & (el0 >= 0) & (el0 <= el1) & (c0 >= -1) & (c1 <= 1) & (c0 <= c1)
        edges, status = domain.domain_edges(e, bounds, **options)
    return valid, edges, status, c0, c1


def seed_edges(energy, edges, seed_panels):
    safe = jnp.log(energy - edges)
    lo, hi = safe[1:], safe[:-1]
    seed = jnp.linspace(0., 1., seed_panels + 1)
    candidate = lo[:, None] + (hi - lo)[:, None] * seed[None, :]
    left, right = candidate[:, :-1].reshape(-1), candidate[:, 1:].reshape(-1)
    count = jnp.sum(right > left, dtype=jnp.int32)
    ordering = jnp.argsort(~(right > left), stable=True)
    return count, left[ordering], right[ordering]


def evaluate_panel(energy, lo, hi, transfer_rule, *, c0=-1., c1=1., clip_cosine=False, **options):
    """Evaluate a single shared 7/15 embedded log-transfer-energy panel."""
    node = jnp.asarray([0., *_NODES, *(-x for x in _NODES)])
    kronrod, gauss = jnp.asarray(_KRONROD), jnp.asarray(_GAUSS)

    def nonempty(_):
        half = (hi - lo) / 2
        nu = jnp.exp((hi + lo) / 2 + half * node)
        values, status = jax.lax.map(lambda el: domain.transfer_integral(
            energy, el, transfer_rule, cosine_lower=c0, cosine_upper=c1, clip_cosine=clip_cosine,
            transfer_mapping='log', split_transfer=True, **options), energy - nu)
        terms = values * nu
        pair = terms[1:8] + terms[8:]
        high = half * (_K_CENTER * terms[0] + jnp.sum(kronrod * pair))
        low = half * (_G_CENTER * terms[0] + jnp.sum(gauss * pair[1::2]))
        state = jnp.where(jnp.any(status == Status.INVALID_INPUT), Status.INVALID_INPUT, jnp.max(status))
        state = jnp.where((state <= Status.PHYSICAL_ZERO) & ~jnp.isfinite(high), Status.NONCONVERGED, state)
        return high, jnp.abs(high - low), state

    return jax.lax.cond(hi > lo, nonempty, lambda _: (jnp.asarray(0.), jnp.asarray(0.),
                        jnp.asarray(Status.PHYSICAL_ZERO, dtype=jnp.int64)), None)


def initialize(count, left, right, initial, max_panels):
    pad = max_panels - left.shape[0]
    values, errors, status = initial
    return (count, jnp.pad(left, (0, pad)), jnp.pad(right, (0, pad)), jnp.pad(values, (0, pad)),
            jnp.pad(errors, (0, pad)), jnp.pad(status, (0, pad), constant_values=Status.PHYSICAL_ZERO))


def unfinished(state, max_panels, relative_tolerance, absolute_tolerance):
    count, _, _, values, errors, statuses = state
    enough = jnp.sum(errors) <= absolute_tolerance + relative_tolerance * jnp.abs(jnp.sum(values))
    return (count < max_panels) & ~enough & jnp.all(statuses <= Status.PHYSICAL_ZERO)


def split(state):
    _, left, right, _, errors, _ = state
    index = jnp.argmax(errors)
    mid = (left[index] + right[index]) / 2
    return index, left[index], mid, right[index]


def subdivide(state, index, mid, lower, upper):
    count, left, right, values, errors, status = state
    v0, e0, s0 = lower
    v1, e1, s1 = upper
    left = left.at[count].set(mid)
    right = right.at[count].set(right[index]).at[index].set(mid)
    values = values.at[count].set(v1).at[index].set(v0)
    errors = errors.at[count].set(e1).at[index].set(e0)
    status = status.at[count].set(s1).at[index].set(s0)
    return count + 1, left, right, values, errors, status


def finish(state, relative_tolerance, absolute_tolerance):
    _, _, _, values, errors, status = state
    value, error = jnp.sum(values), jnp.sum(errors)
    worst = jnp.where(jnp.any(status == Status.INVALID_INPUT), Status.INVALID_INPUT, jnp.max(status))
    enough = jnp.isfinite(error) & (error <= absolute_tolerance + relative_tolerance * jnp.abs(value))
    final = jnp.where(worst > Status.PHYSICAL_ZERO, worst, jnp.where(~enough, Status.NONCONVERGED,
                      jnp.where(value == 0, Status.PHYSICAL_ZERO, Status.OK)))
    return value, error, final


def integral(energy, transfer_rule, *, bounds=None, max_panels=96, seed_panels=2,
             relative_tolerance=1e-6, absolute_tolerance=1e-29, **options):
    """Bounded embedded energy refinement with a separate inner-rule check."""
    if type(max_panels) is not int or type(seed_panels) is not int or seed_panels < 1:
        raise ValueError('Explicit static positive AR adaptive panel budget required')
    e = jnp.asarray(energy)
    valid, edges, chart_status, c0, c1 = chart(e, bounds, **options)
    if max_panels < (edges.size - 1) * seed_panels:
        raise ValueError('AR budget smaller than the seeded energy chart')

    def evaluate(lo, hi):
        return evaluate_panel(e, lo, hi, transfer_rule, c0=c0, c1=c1, clip_cosine=bounds is not None, **options)

    def calculate(_):
        count, left, right = seed_edges(e, edges, seed_panels)
        initial = jax.lax.map(lambda pair: evaluate(*pair), (left, right))
        state = initialize(count, left, right, initial, max_panels)

        def refine(state):
            index, lo, mid, hi = split(state)
            return subdivide(state, index, mid, evaluate(lo, mid), evaluate(mid, hi))

        state = jax.lax.while_loop(
            lambda state: unfinished(state, max_panels, relative_tolerance, absolute_tolerance), refine, state)
        return finish(state, relative_tolerance, absolute_tolerance)

    value, error, status = jax.lax.cond(valid & (chart_status == Status.OK), calculate,
        lambda _: (jnp.asarray(0.), jnp.asarray(0.), jnp.asarray(Status.PHYSICAL_ZERO, dtype=jnp.int64)), None)
    status = jnp.where(~valid, Status.INVALID_INPUT, jnp.where(chart_status > Status.PHYSICAL_ZERO, chart_status, status))
    return projection.Result(jnp.where(status == Status.INVALID_INPUT, jnp.nan, value), status,
                             jnp.where(status <= Status.PHYSICAL_ZERO, Status.UNQUALIFIED, status), error)
