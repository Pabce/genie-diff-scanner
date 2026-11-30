"""Laboratory transfer quadrature for the asymmetric local RPA Coulomb tensor."""
import jax
import jax.numpy as jnp

from . import nuclear_nieves_total as total
from . import nuclear_nieves_fermi as fermi
from . import nuclear_nieves_lindhard_geometry as lindhard
from . import nuclear_nieves_provider as provider
from . import nuclear_nieves_rpa as rpa
from . import nuclear_nieves_tensor as tensor
from . import nuclear_qel_com as com
from . import nuclear_qel_transfer as phase
from . import nuclear_coulomb as coulomb
from ..core.contracts import Status
from ..numerics.moving_boundary import gauss_legendre


def moving_transfer(ff, template, spec, energy, radius, p, controls, settings, *,
                    initial_mass, final_mass, lepton_mass, hbarc, gf, pion_mass, q2_min, axial_model="Dipole"):
    """Integrate an accepted local generated state over its physical recoil support."""
    target = spec.target
    mi, mf, ml = initial_mass, final_mass, lepton_mass
    hc, mpi, qmin = hbarc, pion_mass, q2_min
    small = provider.NATIVE_SMALL
    mass = (mi + mf) / 2
    medium = fermi.resolve(target, radius, local_branch=True, hbarc=hc)
    kf, kf_recoil = medium.kf_initial, medium.kf_final
    potential = coulomb.literal_potential(controls, target, radius)
    voltage = potential.values[0]
    neutrino = spec.probe_pdg > 0
    sign = 1 if neutrino else -1
    first, second = (kf, kf_recoil) if neutrino else (kf_recoil, kf)
    state = template._replace(pauli_kf=kf_recoil)
    ne,nd,scan,nring=settings
    er,dr=gauss_legendre(ne),gauss_legendre(nd)
    enode=jnp.sin(jnp.pi*er.nodes/2)**2
    ew=jnp.pi/2*jnp.sin(jnp.pi*er.nodes)*er.weights
    phi=jnp.arange(nring)*2*jnp.pi/nring
    eo=jnp.hypot(mi,p)
    bound=com.bind(state._replace(momentum=jnp.array([0.,0.,p])),spec,mi)
    eb=bound.energy
    sys=energy+eb
    elmin=ml+jnp.abs(voltage)
    elmax=sys-jnp.maximum(eo,jnp.hypot(mf,kf_recoil))
    def domain(el):
        physical=phase.transfer_range(el,energy,sys,p,ml,mf)
        q0=sys-el-eo
        leff=el-sign*voltage
        peff=jnp.sqrt(jnp.maximum((leff-ml)*(leff+ml),1e-250))
        a=peff/jnp.maximum(physical.lepton_momentum,1e-125)
        shift=(1.-a)*(energy*energy-a*physical.lepton_momentum**2)
        def effective(d): return jnp.sqrt(jnp.maximum(a*d*d+shift,0.))
        lo=jnp.maximum(physical.lower,jnp.hypot(energy-el,jnp.sqrt(qmin)))
        hi=physical.upper
        dlo=jnp.maximum(effective(lo),jnp.hypot(q0,jnp.sqrt(small)))
        dhi=effective(hi)
        valid=(hi>lo)&(dhi>dlo)&(q0>0)&(leff>ml)
        return physical,lo,hi,q0,leff,peff,a,shift,dlo,dhi,valid

    def surfaces(el):
        _,lo,hi,q0,leff,_,_,_,dl,dh,_=domain(el)
        fe1,fe2=jnp.hypot(mass,first),jnp.hypot(mass,second)
        ds=jnp.asarray([dl,dh])
        eps=2*jnp.pi*small/(mass*mass)
        space=jnp.maximum(ds**2-q0*q0,small)
        shell=ds*jnp.sqrt(1+4*mass*mass/space)-q0-2*fe1-2*eps*ds
        roots=total._rpa_momentum_cuts(q0,mass,medium.symmetric_kf,hc)
        return jnp.concatenate((jnp.asarray([hi-lo,dh-dl,leff-ml,fe2-q0-fe1]),
               fe2-q0-fe1-eps*ds,shell,(ds[None,:]**2-roots[:,None]).ravel()))
    def at_energy(el):
        ps,lo,hi,q0,leff,peff,a,shift,eflow,efhigh,allowed=domain(el)
        def occupied():
            interval=lindhard.interval(q0,first,second,mass,small,eflow,efhigh)
            def integrate():
                inverse=lambda d:jnp.sqrt(jnp.maximum((d*d-shift)/a,0.))
                x=jnp.maximum(lo,inverse(interval.lower)); y=jnp.minimum(hi,inverse(interval.upper))
                def response(d):
                    de=jnp.sqrt(a*d*d+shift)
                    q2=de*de-q0*q0
                    amplitude=provider._amplitude(ff,q2,mi,energy,target,mpi,form_factors=None,
                        elastic_model='BBA07',axial_model=axial_model,kmax=4,q4_limit=True,
                        axial_options=None,elastic_options=None,enhancement_parameters=None,enhancement_selection=None)[0]
                    pol=rpa.polarization(q0,de,medium.density,medium.central_density,kf,kf_recoil,mass,
                        hbarc=hc,pion_mass=mpi,is_neutrino=neutrino)
                    def ring(theta):
                        beam,lepton,hit=phase.vectors(energy,el,d,p,eo,ml,ps.recoil_momentum,theta)
                        transfer=beam[1:]-a*lepton[1:]
                        def rotated(x):
                            y=provider.rotate_to_transfer(jnp.concatenate((x[1:],x[:1])),transfer)
                            return jnp.concatenate((y[3:],y[:3]))
                        return tensor.contraction(*(rotated(s) for s in (beam,hit,lepton)),q0,de,mass,amplitude,
                             probe_sign=sign,polarization=pol.coefficients).value
                    # The public native density returns physical zero at the imU veto.
                    # Invalid polarization still invalidates the required integration node.
                    return jnp.where(pol.valid,
                        jnp.where(pol.imaginary > small, 0., jnp.mean(jax.vmap(ring)(phi))), jnp.nan)
                exact=total._rpa_momentum_cuts(q0,mass,medium.symmetric_kf,hc)
                zero=lindhard.interval(q0,first,second,mass,0.,eflow,efhigh)
                effective_edges=jnp.concatenate((jnp.sqrt(jnp.maximum(exact,0.)),
                    jnp.where(zero.open,jnp.asarray([zero.lower,zero.upper]),interval.lower)))
                physical_edges=jnp.clip(jax.vmap(inverse)(effective_edges),x,y)
                cuts=jnp.sort(jnp.concatenate((jnp.asarray([x,y]),physical_edges)))
                dx=jnp.sin(jnp.pi*dr.nodes/2)**2
                dw=jnp.pi/2*jnp.sin(jnp.pi*dr.nodes)*dr.weights
                def packet(pair):
                    left,right=pair
                    delta=right-left
                    return jax.lax.cond(delta>0.,lambda:delta*jnp.dot(dw,jax.lax.map(response,left+delta*dx)),
                                       lambda:0.)
                con=jnp.sum(jax.lax.map(packet,jnp.stack((cuts[:-1],cuts[1:]),axis=1)))
                return con*peff*leff/(ps.lepton_momentum*el)
            return jax.lax.cond(interval.open,integrate,lambda:0.)
        return jax.lax.cond(allowed,occupied,lambda:0.)
    geometric=phase.lepton_energy_edges(energy,sys,p,ml,mf,transfer_floors=((energy,qmin),))
    edges=jnp.sort(jnp.concatenate((jnp.array([elmin,elmax]),jnp.clip(geometric,elmin,elmax))))
    def panel(edge):
        l,h=edge
        def run():
            cuts=total._cosine_panels(surfaces,l,h,scan)
            def sub(r):
                a,b=r
                return jax.lax.cond(b>a,lambda:jnp.dot(ew,jax.lax.map(at_energy,a+(b-a)*enode))*(b-a),lambda:0.)
            return jnp.sum(jax.lax.map(sub,jnp.stack((cuts[:-1],cuts[1:]),axis=1)))
        return jax.lax.cond(h>l,run,lambda:0.)
    result=jnp.sum(jax.lax.map(panel,jnp.stack((edges[:-1],edges[1:]),axis=1)))
    factor=gf**2*jnp.cos(ff['CabibboAngle'])**2/(32*jnp.pi**2*eo*energy)
    value = result*factor*phase.phase_weight(p,energy)*ff['QEL-CC-XSecScale']*target.count
    return total._status(value, medium.valid & bound.valid & (potential.value_status[0] <= Status.PHYSICAL_ZERO), signed_density=not neutrino)

