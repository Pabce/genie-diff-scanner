"""Uncached KNO-tuned DIS density with explicit consumer parameter trees.

This developing general profile is separate from the existing qualified C12
cached join. Native composition and XML qualification are still pending.
"""
import jax.numpy as jnp
from . import agky_kno,dis_general,dis_native_total,inelastic_phase_space as phase


def uncached_dxy(grid,parameters,energy,x,y,*,fresh_total_profile=False,**options):
    """Native d²σ/dxdy, including distinct PDG-mass and stored-W join inputs."""
    if set(parameters)!={'join','hadronizer','dis'}:raise ValueError('Explicit join, hadronizer and DIS consumers required')
    if not isinstance(fresh_total_profile,bool):raise ValueError('Total-path selector is discrete')
    opts=dict(options)
    mn=opts.get('nucleon_mass',.938272081 if opts['hit_pdg']==2212 else .939565413)
    stored_w=phase.positive_sqrt(opts['mass']**2+2*opts['mass']*energy*y*(1-x))
    kernel=dis_native_total.qpm_fresh_integrand if fresh_total_profile else dis_general.qpm_dxy
    bare=kernel(grid,parameters['dis'],energy,x,y,**opts)
    reduction=agky_kno.uncached_join(parameters['join'],parameters['hadronizer'],energy,x,y,stored_w,
        probe_pdg=opts['probe_pdg'],hit_pdg=opts['hit_pdg'],current=opts['current'],nucleon_mass=mn)
    return jnp.maximum(0.,bare*reduction)
