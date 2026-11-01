"""Explicit binary32 SC storage layout, separate from continuous coefficients.

The input must be the five unrounded APFEL coefficient arrays in native column
order. This layout helper neither computes nor qualifies those coefficients.
It exposes no smooth derivative through rounding; JVP of narrowing is NaN.
"""
import jax
import jax.numpy as jnp


@jax.custom_jvp
def narrow(values):
    """Native real assignment widened to double; not a straight-through cast."""
    return values.astype(jnp.float32).astype(jnp.float64)


@narrow.defjvp
def _narrow_jvp(primals,tangents):
    value=narrow(primals[0])
    return value,jnp.asarray(tangents[0],dtype=value.dtype)*jnp.nan


def pack(first_row, *, terminal_policy):
    """Return [displacement,nf3..6,gluon/PS/NS+/NS-,LO/NLO,F2/FL/F3].

    ``fresh_process_zero`` is an explicit profile for the untouched terminal
    COMMON slot. Previously mutated APFEL processes are outside that contract.
    Grid derivatives are undefined for this literal storage profile.
    """
    if terminal_policy!='fresh_process_zero':
        raise ValueError('Explicit fresh_process_zero terminal profile required')
    first_row=jnp.asarray(first_row)
    if first_row.ndim!=2 or first_row.shape[1]!=5 or first_row.shape[0]<1:
        raise ValueError('Expected nonempty [interval,5] coefficient array')
    r=narrow(first_row)
    n=len(r)
    result=jnp.zeros((n+1,4,4,2,3),dtype=jnp.float64)
    # LO delta, both non-singlet channels and all nf values.
    result=result.at[0,:,2:,0,0].set(1.).at[0,:,2:,0,2].set(1.)
    result=result.at[:n,:,0,1,0].set(r[:,None,1])
    result=result.at[:n,:,0,1,1].set(r[:,None,3])
    for channel in (2,3):
        result=result.at[:n,:,channel,1,0].set(r[:,None,0])
        result=result.at[:n,:,channel,1,1].set(r[:,None,2])
        result=result.at[:n,:,channel,1,2].set(r[:,None,4])
    return jnp.where(jnp.all(jnp.isfinite(first_row)),result,jnp.nan)
