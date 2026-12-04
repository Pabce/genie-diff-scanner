"""Moving Coulomb corrections on disjoint panels of the native LocalFGM bins."""
import jax
import jax.numpy as jnp
from genie_diff_scanner.core.contracts import Status
from genie_diff_scanner.models import free_weak,nuclear_coulomb,nuclear_qel_com
from genie_diff_scanner.models import nuclear_nieves_local_coulomb as response
from genie_diff_scanner.models import nuclear_nieves_total as total
from genie_diff_scanner.numerics.moving_boundary import gauss_legendre
from . import nieves_coulomb_source as stock_source


NAMES=('CoulombScale','nuclear::RFG-NucRemovalE@Pdg=1000060120','QvalueShiftDefault','QEL-Ma')


def required_status(statuses):
    """Collect required rows, giving invalid input precedence across siblings."""
    flags = jnp.asarray(statuses, dtype=jnp.int32)
    return jnp.where(jnp.any(flags == Status.INVALID_INPUT), jnp.int32(Status.INVALID_INPUT), jnp.max(flags))


def signed_status(value, required, valid):
    """Determine the value status of a signed sum over a valid source."""
    passed = jnp.where(jnp.isfinite(value),
                       jnp.where(value == 0., Status.PHYSICAL_ZERO, Status.OK), Status.INVALID_INPUT)
    return jnp.int32(jnp.where(valid, jnp.where(required <= Status.PHYSICAL_ZERO, passed, required),
                               Status.INVALID_INPUT))


def make_kernels(doc,resolved,panels,rules,coordinates):
    """Return prepare and moving-bin matrix callbacks for the checked helper.

    panels[bin,panel,(lo,hi)] is a complete disjoint normalized-radius plan;
    zero-width padding is allowed. Full declaration validation is the caller's
    obligation. Bin0 is retained explicitly even though its moving mass is0.
    The separate finite-empty atom is not included by these moving callbacks.
    """
    physical=doc['constants'];target=resolved.child.target
    spec=nuclear_qel_com.Spec(target,14,'UseNuclearModel',True)
    template=nuclear_qel_com.State(*(jnp.asarray(doc['state'][k]) for k in nuclear_qel_com.State._fields))
    config=total.NativeConfig(do_rpa=False)
    options={k:physical[k] for k in ('initial_mass','final_mass','lepton_mass','gf','pion_mass','q2_min','hbarc')}
    panels=jnp.asarray(panels,dtype=jnp.float64)
    if panels.ndim!=3 or panels.shape[0]!=resolved.child.spec.nbins or panels.shape[2]!=2:
        raise ValueError('Declare the complete original histogram-bin panel plan')
    preparations={};evaluators={}
    for label,axis in rules.items():
        radial,front,momentum,el,d,scan,potential,compression=axis
        def prepare(parameters,radial=radial,front=front):
            child=resolved.rebind(parameters)
            controls=total.Controls(parameters['NUCL-R0'],parameters['IntegralNuclearInfluenceCutoffEnergy'],
                nuclear_coulomb.Parameters(parameters['NUCL-R0'],parameters['CoulombScale'],physical['alpha'],physical['hbarc']))
            return stock_source.prepare(child,controls,config,physical['initial_mass'],
                front_shells=doc['coulomb_correction']['front_shells'],order=radial,front_order=front)
        preparations[label]=jax.jit(prepare)
        def make_evaluator(momentum,el,d,scan,potential,compression):
            rule=gauss_legendre(momentum)
            def one_bin(parameters,points,source,index):
                vector=jnp.asarray([parameters[k] for k in coordinates], dtype=jnp.float64)
                width=parameters['nuclear::LFG-MomentumMax']/resolved.child.spec.nbins
                momenta=(index+rule.nodes)*width
                end=3.*parameters['NUCL-R0']*target.a**(1./3.)
                limits=panels[index]*end
                def at_point(row):
                    def selected(values):
                        current=dict(parameters,**dict(zip(coordinates,values,strict=True)))
                        ff={k:current[k] for k in free_weak.cc_parameter_keys()}
                        state=template._replace(removal=current[NAMES[1]])
                        def panel(bounds):
                            def occupied():
                                quadrature=stock_source.compress_panel(source,index,bounds[0],bounds[1],order=compression)
                                def radius(pair):
                                    r,w=pair
                                    def positive():
                                        voltage=nuclear_coulomb.potential(nuclear_coulomb.Parameters(
                                            current['NUCL-R0'],current[NAMES[0]],physical['alpha'],physical['hbarc']),
                                            target,r,gauss_legendre(potential),mode=config.coulomb_rmax_mode)
                                        def at(p):
                                            a=response.moving_response(ff,state,spec,row[0],r,p,voltage.total,current[NAMES[2]],(el,d,scan),**options)
                                            b=response.moving_response(ff,state,spec,row[0],r,p,0.,current[NAMES[2]],(el,d,scan),**options)
                                            status=required_status(jnp.stack((a.value_status[0], b.value_status[0])))
                                            tie=(a.gradient_status[0]==Status.UNDEFINED_DERIVATIVE)|(b.gradient_status[0]==Status.UNDEFINED_DERIVATIVE)
                                            return a.total-b.total,status,tie
                                        value,status,tie=jax.lax.map(at,momenta)
                                        flags=required_status(jnp.append(status, voltage.value_status[0]))
                                        return w*jnp.dot(rule.weights,value),flags,jnp.any(tie)
                                    return jax.lax.cond(w>0.,positive,lambda:(jnp.asarray(0.),jnp.int32(Status.PHYSICAL_ZERO),jnp.asarray(False)))
                                value,flags,tie=jax.lax.map(jax.checkpoint(radius),(quadrature.radius,quadrature.weight))
                                return jnp.sum(value),jnp.where(quadrature.valid,required_status(flags),jnp.int32(Status.INVALID_INPUT)),jnp.any(tie)
                            return jax.lax.cond(bounds[1]>bounds[0],occupied,
                                lambda:(jnp.asarray(0.),jnp.int32(Status.PHYSICAL_ZERO),jnp.asarray(False)))
                        values,flags,ties=jax.lax.map(jax.checkpoint(panel),limits)
                        value=jnp.sum(values)
                        status=signed_status(value,required_status(flags),source.valid)
                        gradient=jnp.where(status<=1,jnp.where(jnp.any(ties),Status.UNDEFINED_DERIVATIVE,status),status)
                        return value,(value,status,gradient)
                    columns,(value,status,gradient)=jax.jacfwd(selected,has_aux=True)(vector)
                    return value,columns,status,jnp.full((len(coordinates),),gradient,dtype=jnp.int32)
                return jax.lax.map(at_point,points)
            return jax.jit(one_bin)
        evaluators[label]=make_evaluator(momentum,el,d,scan,potential,compression)
    def prepare(parameters,points,rule):
        return preparations[rule](parameters)
    def correction(parameters,points,rule,start,stop,prepared):
        if stop!=start+1:raise ValueError('Moving correction pieces must each cover one complete original bin')
        return evaluators[rule](parameters,points,prepared,jnp.asarray(start))
    return prepare,correction
