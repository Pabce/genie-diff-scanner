"""Common fixed-state Nieves QE angular density for the local provider."""
import math

import jax.numpy as jnp

from .contracts import Current, Interaction, Status
from .nieves_stationary import OBSERVABLE as STATIONARY, compile_nieves_stationary, form_factor_registry
from .prediction_adapter import compile_prediction
from ..models import free_weak, nuclear_general, nuclear_nieves_provider, nuclear_qel_com


def compile_nieves_qe(spec, *, interaction, observable, numerics=None, free_parameters=None, asset_root=None):
    from .nieves_total import OBSERVABLES,compile_nieves_total
    if "generated_g24_source_rule" in spec:
        from .nieves_g24_source_controls import compile_g24_source_controls

        return compile_g24_source_controls(
            spec, interaction=interaction, observable=observable, numerics=numerics,
            free_parameters=free_parameters, asset_root=asset_root,
        )
    if 'generated_g18_signed_rule' in spec:
        from .nieves_g18_signed_rpa import compile_stock_signed_rpa_total
        return compile_stock_signed_rpa_total(spec, interaction=interaction, observable=observable,
            numerics=numerics, free_parameters=free_parameters, asset_root=asset_root)
    if observable in OBSERVABLES:
        if 'generated_rpa_rule' in spec:
            from .nieves_generated_rpa import compile_generated_rpa_total
            return compile_generated_rpa_total(spec,interaction=interaction,observable=observable,
                numerics=numerics,free_parameters=free_parameters,asset_root=asset_root)
        return compile_nieves_total(spec,interaction=interaction,observable=observable,
                                    numerics=numerics,free_parameters=free_parameters,asset_root=asset_root)
    if 'fermi_table' in spec and 'fixed_state' in spec:
        from .nieves_averaged import compile_nieves_held
        return compile_nieves_held(spec, interaction=interaction, observable=observable, numerics=numerics,
                                   free_parameters=free_parameters)
    if observable == STATIONARY:
        return compile_nieves_stationary(spec, interaction=interaction, numerics=numerics, free_parameters=free_parameters)
    fields = {'schema_version', 'algorithm', 'configuration', 'reference_profile', 'parameters', 'assets',
              'selectors', 'fixed_state', 'constants'}
    if set(spec) != fields or spec['assets'] or spec['configuration'] not in ('Dipole', 'DipoleNoCoulomb', 'DipoleNoPauli', 'DipoleNoRPA','ZExp'):
        raise NotImplementedError('Explicit named fixed-state Nieves provider profile required')
    if observable != 'fixed_state_d2Sigma_dcostheta_star_dphi_star':
        raise NotImplementedError('This route exposes the fixed-state Nieves COM angular density')
    if not isinstance(interaction, Interaction):
        raise TypeError('Typed Interaction required')
    target, probe = interaction.target, interaction.probe_pdg
    if (target.kind=='electron' or interaction.process!='QEL' or interaction.current!=Current.CC
            or abs(probe) not in (12,14,16) or interaction.hit_pdg!=(2112 if probe>0 else 2212)
            or (probe>0 and target.A==target.Z) or (probe<0 and target.Z==0)):
        raise NotImplementedError('Explicit free or nuclear CCQE state with the signed probe hit required')
    selectors = dict(spec['selectors'])
    axial = 'ZExp' if spec['configuration']=='ZExp' else 'Dipole'
    expected = {'FormFactorsAlg': 'genie::LwlynSmithFFCC/'+axial,
                'ElasticFormFactorsModel': 'genie::BBA07ELFormFactorsModel/Default',
                'AxialFormFactorModel': f'genie::{axial}AxialFormFactorModel/Default',
                'empty_target_provider': 'genie::LocalFGM/Default', 'PrintDebugData': False,
                'QvalueShifterAlg': None}
    if any(selectors.pop(k, None) != v for k, v in expected.items()) or spec['selectors'].get('PrintDebugData') is not False:
        raise NotImplementedError('Ordinary local-provider BBA07 tensor without Q-value shifting required')
    kmax, q4_limit = 4, True
    if axial=='ZExp':
        kmax = selectors.pop('QEL-Kmax',None)
        q4_limit = selectors.pop('QEL-Q4limit',None)
        if type(kmax) is not int or kmax<1 or type(q4_limit) is not bool:
            raise ValueError('Explicit native axial z expansion order and Q4 selector required')
    if set(selectors) != {'do_rpa', 'do_coulomb', 'do_pauli', 'binding_mode'} or any(
            type(selectors[k]) is not bool for k in ('do_rpa', 'do_coulomb', 'do_pauli')):
        raise ValueError('Explicit native RPA, Coulomb, Pauli and binding selectors required')
    configured = spec['configuration']
    expected_flags = (configured != 'DipoleNoRPA', configured != 'DipoleNoCoulomb', configured != 'DipoleNoPauli')
    if tuple(selectors[k] for k in ('do_rpa', 'do_coulomb', 'do_pauli')) != expected_flags:
        raise ValueError('Named configuration and native medium selectors disagree')
    state = dict(spec['fixed_state'])
    if set(state) != set(nuclear_qel_com.State._fields):
        raise ValueError('Explicit held four-vector inputs, target masses and Fermi states required')
    momentum = tuple(state.pop('momentum'))
    if len(momentum) != 3 or any(type(v) not in (int, float) or not math.isfinite(v)
                                 for v in (*momentum, *state.values())):
        raise ValueError('Finite held state and momentum components required')
    fixed = nuclear_qel_com.State(momentum, **state)
    if target.A==1:
        from ..models.nuclear_nieves_total import FreeTarget
        if selectors['binding_mode']!='OnShell':
            raise ValueError('The free Nieves state uses native OnShell binding')
        nuclear=FreeTarget(probe>0)
    else:
        nuclear=nuclear_general.Target(target.A,target.Z,probe>0)
    profile=nuclear_qel_com.Spec(nuclear,probe,selectors['binding_mode'],selectors['do_pauli'])
    constants = dict(spec['constants'])
    if set(constants) != {'potential', 'radius', 'hbarc', 'initial_mass', 'final_mass', 'lepton_mass',
                          'gf', 'pion_mass', 'q2_min'} or any(type(v) not in (int, float) or not math.isfinite(v)
                                                            for v in constants.values()):
        raise ValueError('Explicit finite held-state Coulomb, radius and physical constants required')
    if target.A==1 and constants['potential']!=0.:
        raise ValueError('Native free target has zero Coulomb potential')
    if set(spec['parameters']) != set(free_weak.cc_parameter_keys(axial_model=axial,kmax=kmax)):
        raise ValueError('Exact live form-factor and owning rate controls required')

    def point(p, row):
        result = nuclear_nieves_provider.differential_at_potential(p, fixed, profile, *row,
            do_rpa=selectors['do_rpa'], do_coulomb=selectors['do_coulomb'], local_branch=True,
            axial_model=axial,kmax=kmax,q4_limit=q4_limit,**constants)
        if axial=='ZExp' and (kmax!=4 or not q4_limit):
            return result
        # All represented coordinates enter only the fixed-state amplitude.
        gradient = jnp.where(result.gradient_status == Status.UNQUALIFIED, result.value_status, result.gradient_status)
        return result._replace(gradient_status=gradient)

    def available(p, _, _selected):
        regular = p['AnomMagnMoment-P'] != 0.
        for family in ('Gep','Gmp'):
            regular &= jnp.all(jnp.array([p[f'BBA07-{family}-b{i}'] for i in range(1,4)])>0.)
        if axial=='ZExp':
            return regular & (p['QEL-Tcut']>0.) & (p['QEL-T0']<p['QEL-Tcut'])
        return regular & (p['QEL-Ma']>0.)

    def boundary(p, _, selected):
        name = 'QEL-CC-XSecScale'
        return (p[name] == 0) if name in selected else False

    return compile_prediction(spec, interaction=interaction, observable=observable,
                              coordinates=('energy_GeV', 'costheta_star', 'phi_star'),
                              measure=nuclear_nieves_provider.MEASURE, fine=point, numerics=numerics,
                              free_parameters=free_parameters, registry=form_factor_registry(spec),
                              boundary=boundary,available=available)
