"""Separate complete finite-empty source atom for the LocalFGM Coulomb correction."""
import jax
import jax.numpy as jnp
from genie_diff_scanner.core.contracts import Status
from genie_diff_scanner.models import free_weak,nuclear_coulomb,nuclear_qel_com,nuclear_general
from genie_diff_scanner.models import nuclear_nieves_total as total
from genie_diff_scanner.numerics.moving_boundary import gauss_legendre
from .nieves_coulomb_bins import NAMES, required_status, signed_status


def make_atom_kernel(doc,resolved,coordinates,*,potential_order=64):
    physical=doc['constants'];target=resolved.child.target
    spec=nuclear_qel_com.Spec(target,14,'UseNuclearModel',True)
    template=nuclear_qel_com.State(*(jnp.asarray(doc['state'][k]) for k in nuclear_qel_com.State._fields))
    config=total.NativeConfig(do_rpa=False)
    rule=total.Rule(**doc['coulomb_correction']['atom_rule'])
    potential_rule=gauss_legendre(potential_order)
    options={k:physical[k] for k in ('initial_mass','final_mass','lepton_mass','gf','pion_mass','q2_min','hbarc')}
    @jax.jit
    def atom(parameters,points,source):
        vector=jnp.asarray([parameters[k] for k in coordinates], dtype=jnp.float64)
        def point(row):
            def selected(values):
                p=dict(parameters,**dict(zip(coordinates,values,strict=True)))
                ff={k:p[k] for k in free_weak.cc_parameter_keys()}
                def at(pair):
                    radius,weight=pair
                    def positive():
                        kf=nuclear_general.local_fermi_momentum(radius,target,hbarc=physical['hbarc'])
                        state=template._replace(momentum=jnp.zeros(3),removal=p[NAMES[1]],pauli_kf=kf)
                        potential=nuclear_coulomb.potential(nuclear_coulomb.Parameters(p['NUCL-R0'],p[NAMES[0]],
                            physical['alpha'],physical['hbarc']),target,radius,potential_rule,mode=config.coulomb_rmax_mode)
                        def response(voltage):
                            return total.angular_integral(ff,state,spec,row[0],radius=radius,potential=voltage,
                                relative_q_shift=p[NAMES[2]],config=config,rule=rule,**options)
                        a,b=response(potential.total),response(0.)
                        flags=required_status(jnp.stack((potential.value_status[0],a.value_status[0],b.value_status[0])))
                        tie=(a.gradient_status[0]==Status.UNDEFINED_DERIVATIVE)|(b.gradient_status[0]==Status.UNDEFINED_DERIVATIVE)
                        return weight*(a.total-b.total),flags,tie
                    return jax.lax.cond(weight>0.,positive,
                        lambda:(jnp.asarray(0.),jnp.int32(Status.PHYSICAL_ZERO),jnp.asarray(False)))
                values,flags,ties=jax.lax.map(jax.checkpoint(at),(source.radius,source.atom_weight))
                value=jnp.sum(values)
                status=signed_status(value,required_status(flags),source.valid)
                gradient=jnp.where(status<=1,jnp.where(jnp.any(ties),Status.UNDEFINED_DERIVATIVE,status),status)
                return value,(value,status,gradient)
            columns,(value,status,gradient)=jax.jacfwd(selected,has_aux=True)(vector)
            return value,columns,status,jnp.full((len(coordinates),),gradient,dtype=jnp.int32)
        return jax.lax.map(point,points)
    return atom


def complete_correction(moving,atom,nbins):
    """Keep every original moving bin and exactly one separate atom piece."""
    def correction(parameters,points,rule,start,stop,source):
        if stop!=start+1 or not 0<=start<=nbins:
            raise ValueError('Require complete original-bin or finite-atom piece')
        return (atom(parameters,points,source) if start==nbins else
                moving(parameters,points,rule,start,stop,source))
    return correction
