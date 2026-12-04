"""Reviewed XML controls for the implemented G21 EM C12 branch.

This is a model capability ledger, not the tune-independent XML extractor.
Fixed tables remain model assets. Code constants stay in the low-level physics
tree for phase two, but are deliberately excluded from phase-one fit selection.
"""
from dataclasses import dataclass
from genie_diff_scanner.models.inelastic_parameters import BINDINGS, INACTIVE, DISCRETE
from genie_diff_scanner.observables import c12

RES='genie::BergerSehgalRESPXSec2014/EM-NoPauliBlock'
AGKY='genie::AGKYLowW2019/Default'
BY='genie::BYStrucFunc/Default'
QE='genie::SuSAv2QELPXSec/SuSAv2'
MEC='genie::SuSAv2MECPXSec/Default'


@dataclass(frozen=True)
class Control:
    name: str
    canonical: str
    units: str
    consumers: tuple[str, ...]
    dependencies: tuple[str, ...]
    nonnegative: bool = False
    positive: bool = False
    note: str = ''


def controls():
    records=[]
    for name,path in BINDINGS.items():
        if name=='WeinbergAngle':
            continue  # weak couplings do not affect this electron observable
        canonical='inelastic.'+'.'.join(map(str,path))
        consumers, deps, units = (), (), '1'
        if name=='Wcut':
            consumers=(RES,'genie::KNOTunedQPMDISPXSec/Default',AGKY)
            deps=('res_support','dis_support','multiplicity_spline');units='GeV'
        elif path[0]=='res':
            consumers=(RES,)
            deps=('res_normalization','res_support','res_basis') if path[1]=='nwidths' else ('res_amplitude',)
            units='GeV' if name=='RES-Mv' else 'GeV^2' if name=='RES-Omega' else '1'
        elif name.startswith(('KNO-','DIS-HMultWgt-')):
            consumers=(AGKY,);deps=('multiplicity_spline',)
        elif name=='DIS-EM-XSecScale':
            consumers=('genie::QPMDISPXSec/Default',);deps=('dis_scale',)
        elif name=='NRB-EM-XSecScale':
            consumers=('genie::KNOTunedQPMDISPXSec/Default',);deps=('dis_scale',)
        else:
            consumers=('genie::BYPDF/Default',) if name.startswith('BY-X') else ('genie::GRV98LO/Default',) if name=='PDF-Q2min' else (BY,)
            deps=('dis_structure','dis_quadrature');units='1' if name.startswith('BY-X') else 'GeV^2'
        positive=name in ('RES-Mv','RES-Omega','Wcut','PDF-Q2min','LowQ2CutoffF1F2') or name.startswith(('MaxNWidth','KNO-LevyC'))
        nonnegative=name.endswith('XSecScale') or name.startswith(('DIS-HMult','BY-Cs','BY-Cv'))
        note='XML GetParamDef control; the selected RES XML omits it, so GENIE uses a code default.' if name.startswith('MaxNWidth') else ''
        if name=='PDF-Q2min':note='Nominal 0.8 is nonsmooth in the native PDF implementation; free variation there is rejected.'
        records.append(Control(name,canonical,units,consumers,deps,nonnegative,positive,note))
    records.extend([
        Control('QEL-EM-XSecScale','qe_scale','1',(QE,),('qe_scale',),True),
        Control('MEC-EM-XSecScale','mec_scale','1',(MEC,),('mec_scale',),True),
        Control('RFG-NucRemovalE@Pdg=1000060120','carbon_removal_energy','GeV',(MEC,QE),('mec_coordinates',),True,
                note='Active MEC shift; cancels in C12 QE and is inactive in remnant-mass RES/DIS binding.'),
        Control('NUCL-R0','inelastic.nuclear.r0','fm',('pool:CommonParamList/NUCL',),
                ('nuclear_measure','res_quadrature','dis_quadrature'),positive=True,
                note='Scanner radial support reads CommonParam/NUCL directly; set that XML entry, not only Tunable.'),
    ])
    return tuple(records)


CONTROLS=controls()
BY_NAME={c.name:c for c in CONTROLS}
BY_ALIAS={alias:c for c in CONTROLS for alias in (c.name,c.canonical,c.canonical.removeprefix('inelastic.'))}


def resolve(name):
    if name in BY_ALIAS:
        return BY_ALIAS[name]
    if name in INACTIVE or name in ('WeinbergAngle','dis.weinberg_angle','inelastic.dis.weinberg_angle') or name.startswith('KNO-EM-'):
        raise ValueError(f'{name}: inactive in the implemented electron branch')
    if name in DISCRETE:
        raise ValueError(f'{name}: discrete model selection, not a gradient coordinate')
    if name in ('EM-Q2-min','common.q2_min','inelastic.common.q2_min','FineStructureConstant'):
        raise ValueError(f'{name}: XML control with an unreviewed service/consumer mapping; remains phase-one work')
    try:
        c12.get(c12.Parameters(),name)
    except (NotImplementedError,AttributeError,KeyError):
        raise ValueError(f'{name}: XML capability not implemented/reviewed for this observable') from None
    raise ValueError(f'{name}: not a reviewed XML control; internal inputs are phase two')


def coverage(catalogue):
    """Bind reviewed controls to actual consumer occurrences; never key-only."""
    index={(r['consumer'],r['key']):r for r in catalogue['parameters']}
    report=[]
    for control in CONTROLS:
        entries=[index.get((consumer,control.name)) for consumer in control.consumers]
        found=[e for e in entries if e is not None]
        status='xml_declared' if len(found)==len(entries) else 'xml_optional_code_default' if control.name.startswith('MaxNWidth') else 'missing_consumer_declaration'
        report.append(dict(name=control.name,canonical=control.canonical,units=control.units,
                           dependencies=control.dependencies,origin_status=status,
                           origins=[dict(id=e['id'],value=e['value'],winning_registry=e['winning_registry'],xml_sources=e['xml_sources']) for e in found],
                           note=control.note,validation='See existing RES_DIS, NUCLEAR_RES_DIS and MEC_C12 receipts; this catalogue is not a new physics validation.'))
    return report
