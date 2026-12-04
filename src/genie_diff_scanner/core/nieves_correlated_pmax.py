"""Checked physical radial fill response for the regular correlated pmax owner."""
from dataclasses import dataclass, fields

import jax
import jax.numpy as jnp

from ..models import nuclear_binding_domain as domain
from ..models import nuclear_nieves_correlated_jumps as jumps
from ..models import nuclear_nieves_local_correlated as source
from .contracts import Status
from .nieves_correlated_pieces import CorrelatedPiecePrediction
from .prediction_adapter import valid_status
from ..models import nuclear_general as nuclear


@dataclass(frozen=True)
class CorrelatedPmaxPrediction(CorrelatedPiecePrediction):
    pmax_column: int = 0
    jump_kernel: object = None
    jump_size: int = 0

    def _rule(self, parameters, points, index):
        prediction, columns = super()._rule(parameters, points, index)
        values = []
        statuses = []
        for start in range(0,self.jump_size,self.piece_size):
            count = min(self.piece_size,self.jump_size-start)
            value, valid = self.jump_kernel(parameters, points, index, jnp.asarray(start), count)
            values.append(value)
            statuses.append(valid)
        jump, available = jnp.sum(jnp.stack(values),axis=0),jnp.all(jnp.stack(statuses),axis=0)
        status = prediction.gradient_status
        status = jnp.where(valid_status(status) & ~available[None,:], Status.UNQUALIFIED, status)
        return prediction._replace(gradient_status=status), columns.at[:,self.pmax_column].add(jump)


def jump_operator(resolved, *, config, controls, apply_ff, template, spec, physics,
                  orders, transfer, atom, hbarc, qkey):
    """Apply both signed physical radius factors, normalized by the full law."""
    def differentiate(p, points, index, start, count):
        child = resolved.rebind(p)
        control = controls(p)
        mass = physics['initial_mass']
        end = 3.*control.vertex_r0*child.target.a**(1./3.)
        certificate = domain.local_correlated_remnant_domain(child,end,template.nucleus_mass,mass,hbarc=hbarc)
        law = jumps.radial_contacts(child,control.vertex_r0,hbarc=hbarc)
        momenta = child.parameters.momentum
        _, peak = domain._local_fermi_range(child.target,end,hbarc)
        central = nuclear.local_fermi_momentum(0.,child.target,hbarc=hbarc)
        near_center = jnp.any(law.levels == central)
        eligible = (law.valid & ~law.derivative_boundary & ~near_center
                    & certificate.valid & ~certificate.has_invalid_support
                    & (jnp.floor(1000* momenta.pmax) == child.spec.nbins)
                    & (1000*momenta.pmax != jnp.floor(1000*momenta.pmax))
                    & (momenta.cutoff > peak) & (momenta.cutoff < momenta.pmax))
        factors = law.factors
        ff = apply_ff(p)
        order = orders[index][2]

        def one_energy(row):
            value = row[0]
            compare = (value > 0.) & (value < control.influence_cutoff)

            def each(item):
                k, radii, weights = item

                def at(pair):
                    radius, weight = pair

                    def evaluate():
                        faces = source.response_contacts(child,template,spec,radius,value,initial_mass=mass,
                            final_mass=physics['final_mass'],lepton_mass=physics['lepton_mass'],hbarc=hbarc)
                        rules = jumps.limiting_rules(child,k,initial_mass=mass,order=order,contacts=faces)

                        def rate(state):
                            return source.fixed_radius(ff,template,spec,value,child,radius,config=config,
                                state_panels=1,state_order=order,transfer_orders=transfer,atom_rule=atom,
                                binding_certificate=certificate,relative_q_shift=p[qkey],
                                _state_rule=state,_split_fermi_witness=True,**physics,hbarc=hbarc)

                        core, cell = rate(rules.core), rate(rules.cell)
                        success = (rules.valid & valid_status(core.value_status[0])
                                   & valid_status(cell.value_status[0]))
                        jump = weight*rules.coefficient*(cell.total-core.total)
                        return jump, success & jnp.isfinite(jump)

                    return jax.lax.cond(weight!=0.,evaluate,lambda:(jnp.asarray(0.),jnp.asarray(True)))

                values, success = jax.lax.map(at,(radii,weights))
                return jnp.sum(values), jnp.all(success)

            def evaluate_all():
                indices = jnp.arange(1,child.spec.nbins)
                subset = lambda array:jax.lax.dynamic_slice_in_dim(array,start,count)
                values, valid = jax.lax.map(each,tuple(map(subset,(indices,law.roots.T,factors.T))))
                return jnp.sum(values), jnp.all(valid)

            return jax.lax.cond(eligible & compare, evaluate_all,
                               lambda:(jnp.asarray(0.),jnp.asarray(False)))

        return jax.lax.map(one_energy,points)

    return jax.jit(differentiate,static_argnums=(2,4))


def attach(model, response, coordinate, kernel, size):
    return CorrelatedPmaxPrediction(**{field.name:getattr(model,field.name) for field in fields(model)},
                                    pmax_column=response.index(coordinate),jump_kernel=kernel,jump_size=size)
