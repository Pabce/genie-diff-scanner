"""Bounded evaluation of the regular stock LocalFGM momentum-shape column."""
from dataclasses import replace

import jax
import jax.numpy as jnp

from .contracts import Status
from ..models import nuclear_coulomb as coulomb
from ..models import nuclear_general as nuclear
from ..models import nuclear_nieves_local_coulomb as chart
from ..models import nuclear_nieves_local_shape as shape
from ..models import nuclear_nieves_local_transfer as transfer
from ..models import nuclear_nieves_total as total


def momentum_shape_kernel(*, coordinate, parameters, resolved, apply_ff, template, spec,
                          config, rules, radius_coordinate, shift_coordinate, hbarc, physics):
    """Construct the same complete-law plan for each checked parameter point."""
    schedules = ((2, 6, 24, 3, 12, 32), (3, 10, 32, 4, 24, 64))
    piece_size = 32
    mi = physics['initial_mass']
    contact = {key: physics[key] for key in ('initial_mass','final_mass','lepton_mass','q2_min')}
    inputs = dict(physics, hbarc=hbarc)
    law_inputs = dict(contact, hbarc=hbarc)
    chart_inputs = dict(law_inputs,gf=physics['gf'],pion_mass=physics['pion_mass'])
    atom_rule = total.Rule(cosine=64, azimuth=16, cosine_scan=32)

    def vertex_controls(p):
        return total.Controls(p[radius_coordinate], 1., coulomb.Parameters(hbarc=hbarc))

    def raw(name, index):
        radius_order, first_order, endpoint_order, cell_order, prior_order, distance = schedules[index]
        orders = (32, distance, 12)
        moving_rule = replace(rules[index],momentum=(3,4)[index],
            transfer_energy=(32,64)[index],transfer_momentum=(48,96)[index],
            transfer_scan=(8,12)[index])

        @jax.jit
        def evaluate(p, points, start):
            child = resolved.rebind(p)
            controls = vertex_controls(p)
            shift = p[shift_coordinate]
            pars = apply_ff(p)

            def one(row):
                def state(radius):
                    kf = nuclear.local_fermi_momentum(radius, child.target, hbarc=hbarc)
                    return template._replace(momentum=jnp.zeros(3), removal=child.parameters.removal,
                                             pauli_kf=kf)

                def response(radius, momentum):
                    result = chart.moving_response(pars,state(radius),spec,row[0],radius,momentum,
                                                   0.,shift,orders,**chart_inputs)
                    return shape.ShapeTerm(result.total,result.value_status[0]<=Status.PHYSICAL_ZERO)

                def stationary(radius):
                    return total.angular_integral(pars,state(radius),spec,row[0],radius=radius,
                        potential=0.,relative_q_shift=shift,config=config,rule=atom_rule,**inputs)

                def atom(radius):
                    result = stationary(radius)
                    return shape.ShapeTerm(result.total,result.value_status[0]<=Status.PHYSICAL_ZERO)

                if name=='endpoints':
                    return shape.momentum_numerator_integral(child,template,spec,row[0],controls,
                        config,response,regular_radius_order=radius_order,first_radius_order=first_order,
                        endpoint_order=endpoint_order,part=(start,piece_size),**law_inputs)
                if name=='jumps':
                    return shape.radial_jump_integral(child,template,spec,row[0],p[radius_coordinate],
                        response,atom,prior_order=prior_order,cell_order=cell_order,
                        part=(start,piece_size),**law_inputs)
                result = transfer.stock_expectation(pars,template,spec,row[0],child,config=config,
                    rule=moving_rule,r0=p[radius_coordinate],relative_q_shift=shift,
                    endpoint=stationary,endpoint_vertex_derivative=False,_include_atom=False,**inputs)
                return shape.ShapeTerm(result.total,result.value_status[0]<=Status.PHYSICAL_ZERO)

            return jax.lax.map(one,points)

        return evaluate

    functions = {(i,name):raw(name,i) for i in range(2) for name in ('endpoints','jumps','moving')}
    plans = []
    for index,(radius_order,first_order,*_) in enumerate(schedules):
        definition = jax.eval_shape(lambda p:shape.refined_vertex_rule(
            resolved.rebind(p),vertex_controls(p),config,mi,regular_order=radius_order,
            first_order=first_order),parameters)
        endpoint_starts = range(0,definition.radius.size,piece_size)
        jump_starts = range(0,resolved.child.spec.nbins-1,piece_size)
        plans.append(tuple((name,start) for name,starts in (
            ('endpoints',endpoint_starts),('jumps',jump_starts),('moving',(0,))) for start in starts))

    def column(parameters, points, executor):
        results = []
        for index,plan in enumerate(plans):
            values = {k:jnp.zeros(points.shape[0]) for k in ('endpoints','jumps','moving')}
            good = jnp.ones(points.shape[0], dtype=bool)
            for name,start in plan:
                kernel = functions[index,name]
                def evaluate(p, x, kernel=kernel, start=start):
                    return kernel(p,x,jnp.asarray(start,dtype=jnp.int32))
                output = (evaluate(parameters,points) if executor is None else executor(
                    (index,name,start),evaluate,parameters,points))
                value, valid = map(jnp.asarray,output)
                if value.shape!=good.shape or valid.shape!=good.shape or valid.dtype!=jnp.bool_:
                    raise ValueError('Expected one Local shape value and validity flag per point')
                values[name] += value
                good &= valid & jnp.isfinite(value)
            combined = ((values['endpoints']-values['moving'])/parameters[coordinate]
                        + values['jumps'])
            results.append((combined,good))
        coarse,fine = results
        return coarse[0],fine[0],coarse[1]&fine[1]

    return column
