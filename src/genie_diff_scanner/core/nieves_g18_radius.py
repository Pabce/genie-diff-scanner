"""Moving vertex integration cells for the stock C12 literal Coulomb rule."""
from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import brentq

from ..models import bounded_qag31, nuclear_general
from ..models.bardin_quadrature import _X


def stock_radius_cells(rule, order, target, constants):
    records = rule['rows']
    central = 4 * order
    groups = [records[:central], *(records[i:i+order] for i in range(central,len(records),order))]
    shell_edges = [0.]
    for group in groups:
        x = np.polynomial.legendre.leggauss(len(group))[0]
        r = np.array([row['radius'] for row in group])
        half = (r[-1]-r[0])/(x[-1]-x[0])
        left = r[0] - (1+x[0])*half
        np.testing.assert_allclose(left,shell_edges[-1],atol=1e-12,rtol=0.)
        shell_edges.append(left+2*half)
        for row in group[1:]:
            for key in ('momenta','weights'):
                np.testing.assert_allclose(row[key],group[0][key],atol=3e-13,rtol=0.)
    unit = 3*target.a**(1/3)
    factor = -4*np.pi*constants['alpha']*constants['hbarc']
    abscissae = (np.r_[-np.array(_X[:-1]),0.,_X[:-1]]+1)/2
    fractions = np.unique(np.r_[abscissae, abscissae/2, .5+abscissae/2])

    def density_integrand(r, vertex):
        return target.z*nuclear_general.density(r,target)*r*jnp.minimum(1.,r/vertex)

    def margin(vertex,r0):
        panel = bounded_qag31.embedded(lambda r:density_integrand(r,vertex),0.,unit*r0)
        return 200*panel.raw_difference-panel.mean_deviation

    def potential(vertex,r0):
        panel = bounded_qag31.two_panel(lambda r:density_integrand(r,vertex),0.,unit*r0,
                                         absolute_tolerance=1.,relative_tolerance=1e-4)
        return factor*panel.value

    scan = jax.jit(jax.vmap(margin,(0,None)))
    single = jax.jit(margin)
    partials = jax.jit(jax.vmap(jax.grad(margin,(0,1)),(0,None)))
    def node_values(vertex,velocity,r0):
        def values(r,control):
            return potential(r,control),r*r*nuclear_general.density(r,target)
        return jax.jvp(values,(vertex,r0),(velocity,1.))
    evaluate_nodes = jax.jit(jax.vmap(node_values,(0,0,None)))
    rules = {n:np.polynomial.legendre.leggauss(n) for n in (order,central)}

    @lru_cache(maxsize=3)
    def cells(r0):
        end = unit*r0
        kinks = fractions*end
        grid = np.unique(np.r_[np.linspace(0.,end,8193)[1:],kinks])
        values = np.asarray(scan(grid,r0))
        brackets = np.flatnonzero(np.signbit(values[:-1])!=np.signbit(values[1:]))
        roots = np.array([brentq(lambda r:float(single(r,r0)),grid[i],grid[i+1],xtol=1e-14)
                          for i in brackets])
        dx,dt = partials(roots,r0)
        speeds = np.asarray(-dt/dx)
        if len(roots)!=10 or not np.all(np.isfinite(speeds)):
            raise ValueError('Unresolved stock literal Coulomb panel transitions')
        cuts = np.r_[kinks,roots]
        motion = np.r_[fractions*unit,speeds]
        mapping,radii,velocities,widths,width_slopes = [],[],[],[],[]
        offset = 0
        for i,group in enumerate(groups):
            n = len(group)
            left,right = shell_edges[i:i+2]
            final = i==len(groups)-1
            if final:
                right=end
            inside = (cuts>left)&(cuts<right)
            edges=np.r_[left,cuts[inside],right]
            slopes=np.r_[0.,motion[inside],unit if final else 0.]
            sort=np.argsort(edges)
            edges,slopes=edges[sort],slopes[sort]
            x,w=rules[n]
            for a,b,da,db in zip(edges[:-1],edges[1:],slopes[:-1],slopes[1:],strict=True):
                radii.extend(a+(b-a)*(1+x)/2)
                velocities.extend(da+(db-da)*(1+x)/2)
                widths.extend(w*(b-a)/2)
                width_slopes.extend(w*(db-da)/2)
                mapping.extend(range(offset,offset+n))
            offset+=n
        r,dr,w,dw=map(np.asarray,(radii,velocities,widths,width_slopes))
        (v,density),(dv,ddensity)=evaluate_nodes(r,dr,r0)
        raw=w*np.asarray(density)
        draw=dw*np.asarray(density)+w*np.asarray(ddensity)
        weight=raw/raw.sum()
        dweight=(draw-weight*draw.sum())/raw.sum()
        groups_by_row=[[] for _ in records]
        for i,entry in zip(mapping,zip(r,v.tolist(),weight,dr,dv.tolist(),dweight,strict=True),strict=True):
            groups_by_row[i].append(entry)
        return groups_by_row
    return cells
