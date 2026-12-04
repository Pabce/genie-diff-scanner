"""Typed request rows for native family observers outside the v1 oracle.

An enum name alone does not specify state construction. These contracts retain
auxiliary state fields such as a kaon azimuth and model-specific frame choices.
The observers remain development tools and are never imported by compiled models.
"""
from dataclasses import dataclass
import json
import math
from pathlib import Path
from types import MappingProxyType


@dataclass(frozen=True)
class NativeChart:
    algorithm: str
    phase_space: str
    coordinates: tuple[str, ...]
    auxiliary: tuple[str, ...]
    row_fields: tuple[str, ...]
    integer_fields: tuple[str, ...]
    observer: str
    units: str
    normalization: str
    energy_frame: str
    contract: str
    fixed_fields: tuple[tuple[str, int], ...] = ()
    source_status: str = 'native_density'
    value_field: str = 'value'
    enumerated_fields: tuple[tuple[str, tuple[str, ...]], ...] = ()

    def encode(self, row):
        fixed = dict(self.fixed_fields)
        if set(row) != set(self.row_fields) - fixed.keys():
            raise ValueError('Native state fields differ from the named observer contract')
        values = {**row, **fixed}
        if any(type(values[key]) is not int for key in self.integer_fields):
            raise ValueError('Native IDs and selectors must be integers')
        enums = dict(self.enumerated_fields)
        if any(type(values[key]) is not str or values[key] not in choices for key, choices in enums.items()):
            raise ValueError('Explicit supported native string selector required')
        if any(type(value) not in (int, float) or not math.isfinite(value)
               for key, value in values.items() if key not in enums):
            raise ValueError('Native state coordinates must be finite numbers')
        if values.get('energy_GeV', 0) <= 0:
            raise ValueError('Positive incident energy required')
        for bit in ('assume_free', 'assume_free_electron', 'sea', 'charged_current', 'no_nuclear_correction'):
            if bit in values and values[bit] not in (0, 1):
                raise ValueError('Native flag must be 0 or 1')
        for name in ('costheta_l', 'costheta_pi', 'costheta_star', 'n1'):
            if name in values and not -1 <= values[name] <= 1:
                raise ValueError('Native cosine lies outside [-1, 1]')
        for name in ('n2', 'n3'):
            if name in values and not 0 <= values[name] <= 1:
                raise ValueError('Normalized native chart coordinate lies outside [0, 1]')
        return ' '.join(str(values[key]) for key in self.row_fields) + '\n'


_MK_FIELDS = ('channel', 'probe_pdg', 'energy_GeV', 'W_GeV', 'Q2_GeV2', 'costheta_pi', 'phi_pi', 'dimension')
_SM_FIELDS = ('A', 'Z', 'probe_pdg', 'energy_GeV', 'Q2_GeV2', 'nu_GeV', 'momentum_GeV', 'dimension')
_HE_FIELDS = ('target_pdg', 'probe_pdg', 'current', 'final_pdg', 'energy_GeV', 'n1', 'n2', 'assume_free_electron')
_AR_FIELDS = ('A', 'Z', 'charged_current', 'probe_pdg', 'energy_GeV', 'El_GeV', 'theta_l_rad', 'theta_pi_rad', 'phi_pi_rad')
_QEL_FIELDS = ('probe_pdg', 'A', 'Z', 'energy_GeV', 'px_GeV', 'py_GeV', 'pz_GeV', 'removal_GeV', 'radius_fm',
               'costheta_star', 'phi_star_rad', 'binding_mode')
_BINDING = ('UseNuclearModel', 'UseGroundStateRemnant', 'ValenciaStyleQValue', 'OnShell')
_DIS_FIELDS = ('target_pdg', 'hit_pdg', 'probe_pdg', 'current', 'energy_GeV', 'x', 'y',
               'hit_quark', 'sea', 'assume_free', 'no_nuclear_correction', 'hit_mass_GeV')


def _mk(phase, extra, dimension):
    coords = ('W_GeV', 'Q2_GeV2', *extra)
    return NativeChart('genie::MKSPPPXSec2020', phase, coords,
                       tuple(k for k in ('costheta_pi', 'phi_pi') if k not in coords),
                       _MK_FIELDS, ('channel', 'probe_pdg', 'dimension'), 'reference/res_mk.cxx',
                       'GeV^-5', 'per_nucleon', 'stationary hit nucleon rest',
                       ('MKSPPPXSec2020::XSec rejects dimensions below 3 before evaluating the density.' if dimension == 2
                        else 'Signed SppChannel and physical exclusive final tags; angles use the Adler frame.'),
                       (('dimension', dimension),), 'unsupported_measure' if dimension == 2 else 'native_density')


def _sm(phase, include_momentum):
    coords = ('Q2_GeV2', 'nu_GeV', 'momentum_GeV') if include_momentum else ('Q2_GeV2', 'nu_GeV')
    return NativeChart('genie::SmithMonizQELCCPXSec', phase, coords,
                       () if include_momentum else ('momentum_GeV',), _SM_FIELDS,
                       ('A', 'Z', 'probe_pdg', 'dimension'), 'reference/nuclear_smith_moniz_utility.cxx',
                       'GeV^-6' if include_momentum else 'GeV^-5', 'per_nucleus', 'target rest',
                       'Configured Fermi table, binding and species. The observer requires positive interior p even for the p-integrated phase.',
                       (('dimension', 3 if include_momentum else 2),))


def _he(algorithm):
    return NativeChart('genie::'+algorithm, 'kPSn1n2fE', ('n1', 'n2'), (), _HE_FIELDS,
                       ('target_pdg', 'probe_pdg', 'current', 'final_pdg', 'assume_free_electron'),
                       'reference/he_lepton.cxx', 'GeV^-2', 'per_electron_or_nucleus', 'lab',
                       'Explicit weak current/final-state tag and native normalized chart; free-electron bit sets normalization.')


def _qel(algorithm, observer, *, stationary):
    coords = ('costheta_star', 'phi_star_rad')
    held = ('removal_GeV', 'radius_fm', 'binding_mode')
    if not stationary:
        held = ('px_GeV', 'py_GeV', 'pz_GeV', *held)
    return NativeChart('genie::'+algorithm, 'kPSQELEvGen', coords, held, _QEL_FIELDS,
                       ('probe_pdg', 'A', 'Z'), observer, 'GeV^-2', 'per_nucleus', 'target rest incident energy',
                       'Native COM contraction at an explicitly held hit state and vertex.',
                       tuple((name, 0) for name in ('px_GeV', 'py_GeV', 'pz_GeV')) if stationary else (),
                       enumerated_fields=(('binding_mode', _BINDING[:3] if stationary else _BINDING),))


def _empirical(phase, coordinates, mode):
    fields = ('target_pdg', 'probe_pdg', 'current', 'cluster_pdg', 'energy_GeV', *coordinates, 'mode')
    return NativeChart('genie::EmpiricalMECPXSec2015', phase, coordinates, (), fields,
                       ('target_pdg', 'probe_pdg', 'current', 'cluster_pdg', 'mode'), 'reference/mec_empirical.cxx',
                       'native_shape_weight', 'per_hit_cluster', 'stationary hit cluster rest',
                       'The model returns the unnormalized empirical shape; mode selects the native chart.',
                       (('mode', mode),))


def _dis(algorithm):
    return NativeChart('genie::'+algorithm, 'kPSxyfE', ('x', 'y'),
                       ('hit_quark', 'sea', 'hit_mass_GeV'), _DIS_FIELDS,
                       ('target_pdg', 'hit_pdg', 'probe_pdg', 'current', 'hit_quark', 'sea',
                        'assume_free', 'no_nuclear_correction'), 'reference/dis_general.cxx',
                       'GeV^-2', 'per_nucleon_or_nucleus', 'stationary hit rest',
                       'Direct XSec with an explicit signed struck quark, sea bit, hit mass and nuclear flags.')


def _free_weak(algorithm, total):
    fields = ('hit_pdg', 'probe_pdg', 'energy_GeV', 'Q2_GeV2', 'mode')
    return NativeChart('genie::'+algorithm, 'total' if total else 'kPSQ2fE',
                       () if total else ('Q2_GeV2',), (), fields,
                       ('hit_pdg', 'probe_pdg', 'mode'), 'reference/free_weak.cxx',
                       'GeV^-2' if total else 'GeV^-4', 'per_nucleon', 'stationary hit rest',
                       'Stationary free ion encoding and native XSec or owning Integral selected by mode.',
                       (('mode', 1), ('Q2_GeV2', 0)) if total else (('mode', 0),),
                       'native_total' if total else 'native_density')


def _nieves_mec(transfer):
    coordinates = ('q0_GeV', 'q3_GeV') if transfer else ('Tl_GeV', 'costheta_l')
    fields = ('target_pdg', 'probe_pdg', 'current', 'channel', 'energy_GeV', *coordinates, 'weight', 'mode')
    return NativeChart('genie::NievesSimoVacasMECPXSec2016',
                       'converted_q0_q3_request' if transfer else 'kPSTlctl', coordinates, ('weight',),
                       fields, ('target_pdg', 'probe_pdg', 'mode'), 'reference/mec_nieves.cxx',
                       'GeV^-3', 'per_nucleus', 'target rest',
                       ('Native conversion returns the Tl/cos density and a separate q0/q3 Jacobian.' if transfer
                        else 'Explicit inclusive/pair/Delta tag and Tl/cos coordinates.'),
                       (('mode', int(transfer)),), 'native_conversion' if transfer else 'native_density',
                       enumerated_fields=(('current', ('CC', 'NC')),
                                          ('channel', ('inclusive', 'pn', 'delta', 'delta_pn'))))


_CHARTS = (
    _mk('kPSWQ2fE', (), 2),
    _mk('kPSWQ2ctpfE', ('costheta_pi',), 3),
    _mk('kPSWQ2ctpphipfE', ('costheta_pi', 'phi_pi'), 4),
    _sm('kPSQ2vfE', False),
    _sm('kPSQ2vpfE', True),
    _qel('LwlynSmithQELCCPXSec', 'reference/nuclear_qel_com.cxx', stationary=False),
    _qel('NievesQELCCPXSec', 'reference/nuclear_nieves_stationary.cxx', stationary=True),
    _free_weak('LwlynSmithQELCCPXSec', False), _free_weak('LwlynSmithQELCCPXSec', True),
    _free_weak('AhrensNCELPXSec', False), _free_weak('AhrensNCELPXSec', True),
    _empirical('kPSWQ2fE', ('W_GeV', 'Q2_GeV2'), 0),
    _empirical('kPSTlctl', ('Tl_GeV', 'costheta_l'), 1),
    _dis('QPMDISPXSec'), _dis('AivazisCharmPXSecLO'),
    _nieves_mec(False), _nieves_mec(True),
    NativeChart('genie::KovalenkoQELCharmPXSec', 'kPSQ2fE', ('Q2_GeV2',), ('charm_pdg',),
                ('target_pdg', 'hit_pdg', 'probe_pdg', 'current', 'charm_pdg', 'energy_GeV', 'Q2_GeV2', 'assume_free'),
                ('target_pdg', 'hit_pdg', 'probe_pdg', 'current', 'charm_pdg', 'assume_free'),
                'reference/charm_kovalenko.cxx', 'GeV^-4', 'per_nucleus_or_nucleon', 'stationary hit rest',
                'Explicit signed flavor, weak current, hit and exclusive final charmed baryon.'),
    NativeChart('genie::SlowRsclCharmDISPXSecLO', 'kPSxyfE', ('x', 'y'), ('hit_quark', 'sea', 'hit_mass_GeV'),
                ('target_pdg', 'hit_pdg', 'probe_pdg', 'current', 'energy_GeV', 'x', 'y', 'hit_quark', 'sea',
                 'assume_free', 'no_nuclear_correction', 'hit_mass_GeV'),
                ('target_pdg', 'hit_pdg', 'probe_pdg', 'current', 'hit_quark', 'sea', 'assume_free', 'no_nuclear_correction'),
                'reference/charm_slow.cxx', 'GeV^-2', 'per_nucleus_or_nucleon', 'stationary hit rest',
                'Explicit struck-quark/sea and hit mass remain part of the native state.'),
    NativeChart('genie::AhrensDMELPXSec', 'kPSQ2fE', ('Q2_GeV2',), ('radius_fm',),
                ('target_pdg', 'hit_pdg', 'probe_pdg', 'energy_GeV', 'Q2_GeV2', 'radius_fm', 'assume_free'),
                ('target_pdg', 'hit_pdg', 'probe_pdg', 'assume_free'), 'reference/dark_elastic_nuclear.cxx',
                'GeV^-4', 'per_nucleus_or_nucleon', 'stationary hit rest',
                'Explicit signed dark matter species, stationary nuclear hit, vertex and native assume-free flag.'),
    NativeChart('genie::H3AMNuGammaPXSec', 'total', (), (),
                ('target_pdg', 'hit_pdg', 'probe_pdg', 'energy_GeV', 'assume_free'),
                ('target_pdg', 'hit_pdg', 'probe_pdg', 'assume_free'), 'reference/anomaly_gamma.cxx',
                'GeV^-2', 'per_nucleus_or_nucleon', 'stationary hit rest',
                'Native total and separate differential placeholder readback.', source_status='native_total', value_field='total'),
    _he('GLRESPXSec'), _he('HENuElPXSec'),
    NativeChart('genie::PhotonRESPXSec', 'kPSn1n2fE', ('n1', 'n2'), (),
                ('target_pdg', 'hit_pdg', 'probe_pdg', 'final_pdg', 'energy_GeV', 'n1', 'n2', 'assume_free'),
                ('target_pdg', 'hit_pdg', 'probe_pdg', 'final_pdg', 'assume_free'), 'reference/photon_res_checked.cxx',
                'GeV^-2', 'per_nucleon_or_nucleus', 'stationary hit nucleon rest',
                'The logarithmic x map and equivalent-photon table are selected for the explicit hit and probe.'),
    NativeChart('genie::PhotonCOHPXSec', 'kPSn1n2n3fE', ('n1', 'n2', 'n3'), (),
                ('target_pdg', 'probe_pdg', 'energy_GeV', 'n1', 'n2', 'n3', 'assume_free'),
                ('target_pdg', 'probe_pdg', 'assume_free'), 'reference/photon_coherent_checked.cxx',
                'GeV^-2', 'per_nucleus', 'target rest',
                'This chart uses the native logarithmic s12 and Q² maps and the explicit free bit.'),
    NativeChart('genie::AlamSimoAtharVacasSKPXSec2014', 'kPSTkTlctl',
                ('Tk_GeV', 'Tl_GeV', 'costheta_l'), ('phi_kq',),
                ('target_pdg', 'probe_pdg', 'reaction', 'energy_GeV', 'Tl_GeV', 'Tk_GeV',
                 'costheta_l', 'phi_kq', 'assume_free'), ('target_pdg', 'probe_pdg', 'reaction', 'assume_free'),
                'reference/strange_kaon.cxx', 'GeV^-4', 'per_nucleon_or_nucleus', 'stationary hit nucleon rest',
                'The direct native return depends on held phi_kq despite omission from the phase-space name.'),
    NativeChart('genie::BertuzzoDNuCOHPXSec', 'kPSEDNufE', ('EDNu_GeV',), (),
                ('target_pdg', 'probe_pdg', 'energy_GeV', 'EDNu_GeV'), ('target_pdg', 'probe_pdg'),
                'reference/dark_neutrino.cxx', 'GeV^-3', 'per_nucleus', 'target rest',
                'The observer constructs the outgoing and recoil four-vectors and Q² from the resolved dark mass and outgoing energy.'),
    NativeChart('genie::BergerSehgalCOHPiPXSec2015', 'kPSQ2yfE', ('Q2_GeV2', 'y'), (),
                ('target_pdg', 'probe_pdg', 'charged_current', 'energy_GeV', 'Q2_GeV2', 'y', 'mode'),
                ('target_pdg', 'probe_pdg', 'charged_current', 'mode'), 'reference/coherent_bs.cxx',
                'GeV^-4', 'per_nucleus', 'target rest',
                'The observer updates x from Q²,y and constructs the explicit CC/NC coherent pion state.', (('mode', 0),)),
    NativeChart('genie::BergerSehgalFMCOHPiPXSec2015', 'kPSQ2yfE', ('Q2_GeV2', 'y', 'abs_t_GeV2'), (),
                ('target_pdg', 'probe_pdg', 'charged_current', 'energy_GeV', 'Q2_GeV2', 'y', 'abs_t_GeV2', 'mode'),
                ('target_pdg', 'probe_pdg', 'charged_current', 'mode'), 'reference/coherent_bs_fm.cxx',
                'GeV^-6', 'per_nucleus', 'target rest',
                'Native finite-mass XSec consumes t as a third coordinate even though its phase enum names Q²,y.', (('mode', 0),)),
    NativeChart('genie::ReinDFRPXSec', 'kPSxytfE', ('x', 'y', 'abs_t_GeV2'), ('state_mode',),
                ('probe_pdg', 'charged_current', 'energy_GeV', 'x', 'y', 'abs_t_GeV2', 'state_mode'),
                ('probe_pdg', 'charged_current', 'state_mode'), 'reference/diffractive_rein.cxx',
                'GeV^-4', 'per_nucleon', 'stationary free proton rest',
                'State mode 0 starts fresh; mode 1 explicitly derives W,Q² from the current x,y before native XSec.'),
    NativeChart('genie::AlvarezRusoCOHPiPXSec', 'kPSElOlOpifE', ('El_GeV', 'theta_l_rad', 'theta_pi_rad', 'phi_pi_rad'), (),
                _AR_FIELDS, ('A', 'Z', 'charged_current', 'probe_pdg'), 'reference/coherent_ar_wrapper.cxx',
                'GeV^-3', 'per_nucleus', 'target rest',
                'Density per lepton and pion solid angles. Lepton azimuth is fixed by rotation; pion azimuth is relative.'),
    NativeChart('genie::AlvarezRusoCOHPiPXSec', 'kPSElOlTpifE', ('El_GeV', 'theta_l_rad', 'theta_pi_rad'), ('phi_pi_rad',),
                _AR_FIELDS, ('A', 'Z', 'charged_current', 'probe_pdg'), 'reference/coherent_ar_wrapper.cxx',
                'GeV^-3', 'per_nucleus', 'target rest',
                'Native reduced angular measure from the same state; the solid-angle to polar-angle Jacobians remain explicit.',
                value_field='azimuth_reduced'),
    NativeChart('genie::HEDISPXSec', 'kPSxQ2fE', ('x', 'Q2_GeV2'), (),
                ('target_pdg', 'hit_pdg', 'probe_pdg', 'current', 'energy_GeV', 'x', 'Q2_GeV2',
                 'initial_quark', 'sea', 'final_quark', 'assume_free'),
                ('target_pdg', 'hit_pdg', 'probe_pdg', 'current', 'initial_quark', 'sea', 'final_quark', 'assume_free'),
                'reference/hedis.cxx', 'GeV^-4', 'per_nucleon_or_nucleus', 'stationary hit nucleon rest',
                'Explicit quark and sea tags; the observer derives y,W and evaluates the bounded LO structure-function cache.',
                value_field='value_xq2'),
)

NATIVE_CHARTS = MappingProxyType({(chart.algorithm, chart.phase_space): chart for chart in _CHARTS})
if len(NATIVE_CHARTS) != len(_CHARTS):
    raise ValueError('Native chart identities must be unique')


def encode_rows(algorithm, phase_space, rows):
    """Create the exact input stream for the declared observer and chart."""
    chart = NATIVE_CHARTS[(algorithm, phase_space)]
    encoded = ''.join(chart.encode(row) for row in rows)
    if not encoded:
        raise ValueError('A native chart request must contain at least one row')
    return encoded


def read_rows(path, *, expected_count, value_field='value'):
    """Read an exact-count JSONL observer result, preserving native predicates.

    Numeric zero stays unclassified. Family callers interpret domain status
    from the actual observer's available predicates and source policy.
    """
    with Path(path).open() as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if len(rows) != expected_count + 1 or not all(isinstance(row, dict) for row in rows):
        raise ValueError('Incomplete or malformed native JSONL observer output')
    header, points = rows[0], rows[1:]
    if value_field in header or any(value_field not in point for point in points):
        raise ValueError('Native observer output is missing its header or values')
    for point in points:
        value = point[value_field]
        if value is not None and (type(value) not in (int, float) or not math.isfinite(value)):
            raise ValueError('Native JSONL value must be finite or explicit null')
    return header, points
