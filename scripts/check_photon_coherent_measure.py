"""Development-only conditioning audit of independent PhotonCOH chart rules.

Point-grid roundoff is bounded by mean-value sensitivities of the exact map;
this does not change native-value or derivative science gates.
"""
import jax
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import photon_coherent_integrals as model


def check(energy,bounds,order,panels,threshold_map,target,constants,independent):
    bounds=np.asarray(bounds);c=constants;ml=c.muon_mass;mw=c.born.mass_w
    base,_,valid=model.nodes(bounds,orders=order,panels=panels,threshold_map=threshold_map)
    x,w,_,supported=model.propagator_nodes(energy,target=target,probe_pdg=14,constants=c,bounds=bounds,orders=order,panels=panels,threshold_map=threshold_map)
    xx,ww=independent(bounds,order,energy=energy,target=target,constants=c,rule='log-propagator',panels=panels,threshold_map=threshold_map)
    assert valid and supported
    mass=target.Z*c.proton_mass+(target.A-target.Z)*c.neutron_mass
    g=jax.vmap(lambda v:model.density.chart(energy,0.,v[1],v[2],target_mass=mass,lepton_mass=ml,mass_w=mw))(base)
    bj=g[:,0]/2*jnp.sqrt(g[:,4]);cj=ml*ml-mw*mw+g[:,1]
    dj=model.propagator_complement(g[:,3],g[:,2],ml,mw,cj,bj)
    lj=np.asarray(dj+bj*(1-bounds[0,1]));hj=np.asarray(dj+bj*(1-bounds[0,0]));bj=np.asarray(bj)
    v=np.asarray(base);e=float(energy);threshold=ml+mw
    delta=(2*e*mass-threshold**2)**2-4*(mass*threshold)**2;root=np.sqrt(delta)
    lo=e/(2*e+mass)*(threshold**2+2*e*mass-root);hi=e/(2*e+mass)*(threshold**2+2*e*mass+root)
    s12=np.exp(np.log(lo)+(np.log(hi)-np.log(lo))*v[:,1]);qlo=s12**2*mass/2/e/(2*e*mass-s12);qhi=s12-threshold**2
    q2=np.exp(np.log(qlo)+(np.log(qhi)-np.log(qlo))*v[:,2]);s=s12-q2;a=mw*mw;b=ml*ml;y=a/s;z=b/s
    bn=s12/2*np.sqrt(1+y*y+z*z-2*y-2*z-2*y*z);cn=b-a+s12/2*(1+y-z)
    dn=(b*s+q2/s*((a+b)*(s-a-b)+4*a*b+a*q2))/(cn+bn)
    ln=dn+bn*(1-bounds[0,1]);hn=dn+bn*(1-bounds[0,0])
    eps=np.finfo(float).eps;u=(v[:,0]-bounds[0,0])/(bounds[0,1]-bounds[0,0])
    lmin=np.minimum(lj,ln);lmax=np.maximum(lj,ln);hmin=np.minimum(hj,hn);hmax=np.maximum(hj,hn);bmin=np.minimum(bj,bn)
    dl=abs(lj-ln)+8*eps*lmax;dh=abs(hj-hn)+8*eps*hmax;db=abs(bj-bn)+8*eps*np.maximum(bj,bn)
    log_round=8*eps*(1+abs(np.log(lmin))+abs(np.log(hmax)))
    # Mean-value bounds for g=l^(1-u) h^u, L=log(h/l), n=upper-(g-l)/B.
    dglog=(1-u)*dl/lmin+u*dh/hmin+log_round
    gmax=np.exp((1-u)*np.log(lmax)+u*np.log(hmax))
    lspan_min=np.log(hmin)-np.log(lmax)
    assert np.all(lspan_min>0)
    dL=dl/lmin+dh/hmin+log_round
    node_bound=(gmax*np.expm1(dglog)+dl)/bmin+abs(gmax-lmin)*db/bmin**2
    node_bound+=16*eps*(1+abs(bounds[0,1])+abs(gmax-lmin)/bmin)
    weight_log_bound=dglog+dL/lspan_min+db/bmin+16*eps
    weight_bound=np.expm1(weight_log_bound)
    x=np.asarray(x);w=np.asarray(w);node_error=abs(x[:,0]-xx[:,0]);weight_error=abs(w-ww)/np.minimum(abs(w),abs(ww))
    assert np.all(node_error<=node_bound) and np.all(weight_error<=weight_bound),'Map mismatch exceeds analytic conditioning envelope'
    moments={}
    for label,pts,weights in [('jax',x,w),('numpy',xx,ww)]:
        moments[label]=[float(np.sum(weights*pts[:,0]**k)) for k in range(3)]
        np.testing.assert_allclose(moments[label],[2.,0.,2/3],rtol=0,atol=2e-12)
    return dict(passed=True,max_node_absolute=float(node_error.max()),max_weight_relative=float(weight_error.max()),max_node_error_to_bound=float(np.max(node_error/node_bound)),max_weight_error_to_bound=float(np.max(weight_error/weight_bound)),maximum_node_bound=float(node_bound.max()),maximum_weight_bound=float(weight_bound.max()),sum_absolute_weight_difference=float(np.sum(abs(w-ww))),moments=moments,bound='Mean-value interval envelope for g=l^(1-u)h^u, L=log(h/l), n=upper-(g-l)/B, w proportional to g*L/B; includes floating log/exp budgets',science_gates_unchanged=True)
