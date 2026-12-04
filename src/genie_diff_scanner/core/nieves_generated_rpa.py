"""Checked 1 GeV generated LocalFGM RPA owning total for the qualified C12 profile."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from .contracts import Current, Interaction, Status, Target
from .generated_rpa_atom_piece import make_atom_piece
from .generated_rpa_delta_piece import make_delta_piece
from .generated_rpa_matrix_candidate import attach_generated_rpa
from .nieves_total import TOTAL, compile_nieves_total
from ..models import free_weak, nuclear_general, nuclear_qel_com
from ..models.nuclear_nieves_total import Rule
from ..numerics.moving_boundary import gauss_legendre

CONTROLS=('QvalueShiftDefault','CoulombScale')
MAX_ROWS=12
_PLAN='a009d5727ff7e5f4474bf06eef70e2dfc7cf0ad6a098034e8ec4cd0244dbb45a'
_BASELINE='8670cf085b97a851a51164af7abe4ca69599b0e2211fd7e6b4e01075458b407c'


def compile_generated_rpa_total(spec, *, interaction, observable, numerics=None,
                                free_parameters=None, asset_root=None):
    """Require the independently qualified pair of measures and native profile."""
    supported=Interaction(14,Current.CC,Target(1000060120,12,6),'QEL',2112)
    if interaction!=supported or observable!=TOTAL or spec['selectors'].get('RPA') is not True:
        raise ValueError('Expected the qualified generated C12 RPA owning profile')
    selected=CONTROLS if free_parameters is None else tuple(free_parameters)
    if selected!=CONTROLS:
        raise ValueError('Select the qualified ordered Q-value and Coulomb coordinates')
    doc=dict(spec)
    plan_path=Path(doc.pop('generated_rpa_rule'))
    raw=plan_path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=_PLAN:
        raise ValueError('Require the qualified paired generated RPA source measure')
    plan=json.loads(raw)
    doc['selectors']=dict(doc['selectors'],RPA=False)
    profile=dict(doc)
    profile.pop('reference_profile')
    normalized=json.dumps(profile,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    if hashlib.sha256(normalized).hexdigest()!=_BASELINE:
        raise ValueError('The checked RPA rule requires its qualified C12 physics and baseline settings')
    model=compile_nieves_total(doc,interaction=interaction,observable=observable,
        numerics=numerics,free_parameters=selected,asset_root=asset_root)
    target=nuclear_general.Target(12,6,True)
    template=nuclear_qel_com.State(*(jnp.asarray(doc['state'][k]) for k in nuclear_qel_com.State._fields))
    template=template._replace(removal=doc['parameters']['nuclear::RFG-NucRemovalE@Pdg=1000060120'])
    state=nuclear_qel_com.Spec(target,14,'UseNuclearModel',True)
    phys={k:doc['constants'][k] for k in ('initial_mass','final_mass','lepton_mass','gf','pion_mass','q2_min','hbarc')}
    alpha=doc['constants']['alpha']
    moving=make_delta_piece(template,state,phys,transfer=(32,32,16),alpha=alpha)
    stationary=make_atom_piece(template,state,phys,
        rule=Rule(cosine=96,azimuth=12,cosine_scan=96,rpa_scan=24),alpha=alpha)

    blocks={key:[] for key in ('coarse','fine')}
    for row in plan['states']:
        family=blocks[row['rule']]
        if 'stationary_atom' in row:
            family.append((None,np.asarray(row['stationary_atom'])))
        else:
            momenta=np.asarray(row['momenta'])
            nodes=np.asarray(row['radii_and_mass'])
            for a in range(0,len(nodes),MAX_ROWS):
                block=nodes[a:a+MAX_ROWS]
                family.append((momenta,np.pad(block,((0,MAX_ROWS-len(block)),(0,0)))))

    def correction(params, points, rule, index):
        if np.asarray(points).shape!=(1,1) or float(points[0,0])!=1.:
            raise ValueError('The audited staged generated RPA plan is for the 1 GeV owning response')
        momenta,nodes=blocks[rule][index]
        ff={key:params[key] for key in free_weak.cc_parameter_keys()}
        controls = jnp.asarray([params[k] for k in CONTROLS])
        args = (ff,controls,points[0,0],params['NUCL-R0'],nodes[:,0],nodes[:,1])
        data=(stationary(*args) if momenta is None else
              moving(*args,jnp.asarray(momenta),gauss_legendre(len(momenta)).weights))
        flags=data.flags.reshape((-1,5))
        required=flags[:,[0,1,4]]
        value=jnp.sum(data.values)
        valid=jnp.all((required==Status.OK)|(required==Status.PHYSICAL_ZERO))
        smooth=jnp.all(jnp.isin(flags[:,2:4],jnp.asarray([Status.OK,Status.PHYSICAL_ZERO,Status.UNQUALIFIED])))
        status=jnp.where(valid & jnp.isfinite(value),Status.OK,Status.INVALID_INPUT)
        gradient=jnp.where(status==Status.OK,jnp.where(smooth,Status.OK,Status.UNDEFINED_DERIVATIVE),status)
        matrix=jnp.sum(data.columns,axis=0)[jnp.asarray([CONTROLS.index(k) for k in model.response_coordinates])]
        return value[None],matrix[None,:],status[None],jnp.broadcast_to(gradient,(1,len(CONTROLS)))

    prior=model.parameter_validator

    def validate(parameters):
        if prior is not None:
            prior(parameters)
        # Only the two live response controls leave the pinned measure unchanged.
        # This isolated audit candidate still needs whole-source qualification.
        if any(float(parameters[key]) != value for key, value in doc['parameters'].items()
               if key not in CONTROLS):
            raise ValueError('The generated RPA source measure is bound to its nominal source parameters')

    model=replace(model,parameter_validator=validate)
    return attach_generated_rpa(model,correction=correction,chunks=tuple(map(len,blocks.values())),
                                measure_sha256=_PLAN)
