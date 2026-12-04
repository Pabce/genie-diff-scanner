"""Pure slow-rescaling charm batch helper for scoped qualification campaigns."""
import jax
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.core import Target,Current
from genie_diff_scanner.models import charm_slow as slow
from validate_dis_general import options

def predictor(grid,rows,raw):
    groups={}
    for i,(row,result) in enumerate(zip(rows,raw[1:])):
        t,h,p,c,e,x,y,q,sea,assume,nonuc,mass=row
        key=(t,h,p,c,q,sea,assume,nonuc,mass,result['lepton_mass'],result['em_q2_min'])
        groups.setdefault(key,[]).append((i,e,x,y))
    compiled=[]
    for key,items in groups.items():
        t,h,p,c,q,sea,assume,nonuc,mass,ml,cut=key
        opts=dict(target=Target(t,(t//10)%1000,(t//10000)%1000),hit_pdg=h,probe_pdg=p,current=(Current.EM,Current.CC,Current.NC)[c],mass=mass,lepton_mass=ml,
            hit_quark=(q,bool(sea)) if q else None,assume_free_nucleon=bool(assume),**options(raw[0],'CHARM'))
        opts['phase_space']=opts['phase_space']._replace(em_q2_min=cut)
        kernel=slow.slow_rescaling_dxy
        def build(opts,kernel):return jax.jit(jax.vmap(lambda p,e,x,y:kernel(grid,p,e,x,y,**opts),in_axes=(None,0,0,0)))
        a=np.asarray(items);compiled.append((a[:,0].astype(int),jnp.array(a[:,1]),jnp.array(a[:,2]),jnp.array(a[:,3]),build(opts,kernel)))
    def fn(p):
        output=jnp.zeros(len(rows),dtype=jnp.float64)
        for indices,e,x,y,compiled_fn in compiled:output=output.at[indices].set(compiled_fn(p,e,x,y))
        return output
    return fn

