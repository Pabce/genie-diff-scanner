"""Conservative smooth-cell guard for full XML structure-function derivatives.

This guard is additional to forward validity. It does not certify a finite
parameter neighborhood or an error bound; native finite differences must stay
inside the same interpolation/threshold cell. Selected inactive directions can
have derivatives at a point rejected by this conservative all-coordinate guard.
"""
import jax.numpy as jnp
from genie_diff_scanner.assets.grv98 import diagonal_crossings
from .dis_structure import Constants,scaling_variable,structure_functions


def smooth_for_all_xml(grid,parameters,x,q2,**options):
    """False at known XML-dependent clipping, charm and PDF topology boundaries."""
    p,pdf=parameters['structure'],parameters['pdf']
    model=options.get('model','BY');pdf_model=options.get('pdf_model','BYPDF')
    constants=options.get('constants',Constants())
    values=structure_functions(grid,parameters,x,q2,**options)
    valid=jnp.all(jnp.isfinite(values))
    xi=scaling_variable(p,x,q2,model,constants)
    parent=jnp.maximum(q2,p['PDF-Q2min'])
    effective=jnp.maximum(parent,pdf['PDF-Q2min']) if pdf_model=='BYPDF' else parent
    boundary=(q2==p['PDF-Q2min'])|(q2==p['LowQ2CutoffF1F2'])|(effective==.8)
    if pdf_model=='BYPDF':boundary|=(parent==pdf['PDF-Q2min'])
    # Conservative even when a given coordinate is currently fixed/inactive.
    boundary|=jnp.any(effective==grid.q2)
    diagonals=diagonal_crossings(grid,effective)
    boundary|=jnp.any(xi==grid.x)|jnp.any(xi==diagonals)
    if not options.get('charm_off',False):
        mass=options.get('mass')
        if mass is None:mass=constants.proton_mass if options['hit_pdg']==2212 else constants.neutron_mass
        xc=xi*(1+p['Charm-Mass']**2/q2)
        w2=mass*mass+q2*(1/xi-1)
        threshold=(mass+constants.lightest_charm_hadron_mass)**2
        boundary|=(xc==1)|(w2==threshold)
        active=(xc<1)&(xc>=0)&(w2>threshold)
        boundary|=active&(jnp.any(xc==grid.x)|jnp.any(xc==diagonals))
    return valid&~boundary
