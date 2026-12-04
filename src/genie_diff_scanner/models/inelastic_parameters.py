"""Native parameter names for the implemented elementary electron branch.

Do not pass nuclear or PDF-fit inputs through this resolver as zero gradients.
KNO-EM-* are present in XML but the pinned AGKY reader consumes KNO-* instead.
"""
from genie_diff_scanner.observables.inelastic_w import Parameters

BINDINGS={
 'Wcut':('common','wcut'),
 'RES-EM-XSecScale':('res','scale'),'RES-Mv':('res','mv'),'RES-Omega':('res','omega'),
 'MaxNWidthForN0Res':('res','nwidths',0),'MaxNWidthForGNRes':('res','nwidths',1),'MaxNWidthForN2Res':('res','nwidths',2),
 'DIS-EM-XSecScale':('dis','scale'),'NRB-EM-XSecScale':('dis','nrb_scale'),
 'BY-A':('dis','a'),'BY-B':('dis','b'),'BY-CsU':('dis','cs_u'),'BY-CsD':('dis','cs_d'),
 'BY-Cv1U':('dis','cv1_u'),'BY-Cv2U':('dis','cv2_u'),'BY-Cv1D':('dis','cv1_d'),'BY-Cv2D':('dis','cv2_d'),
 'BY-X0':('dis','x0'),'BY-X1':('dis','x1'),'BY-X2':('dis','x2'),
 'PDF-Q2min':('dis','pdf_q2_min'),'LowQ2CutoffF1F2':('dis','f1f2_q2_min'),
 'WeinbergAngle':('dis','weinberg_angle'),
}
for i,species in enumerate(('vp','vn')):
    for native,field in [('KNO-Alpha','kno_alpha'),('KNO-Beta','kno_beta'),('KNO-LevyC','levy_c')]:
        BINDINGS[native+'-'+species]=('dis',field,i)
    for n in (2,3):BINDINGS[f'DIS-HMultWgt-{species}-EM-m{n}']=('dis',f'mult{n}',i)

INACTIVE={'RES-Ma','RES-Zeta','CKM-Vud','Charm-Mass'}
DISCRETE={'minibooneGV','minibooneGA','IncludeR','Use2016Corrections','BreitWignerWeight','BreitWignerNorm','UseDRJoinScheme','UsePauliBlockingForRES'}


def binding(name):
    if name in BINDINGS:return BINDINGS[name]
    kind='inactive in this EM branch' if name in INACTIVE or name.startswith('KNO-EM-') else 'unsupported discrete alternative' if name in DISCRETE else 'unsupported dependency'
    raise NotImplementedError(f'{name}: {kind}')


def get(p,name):
    path=binding(name);value=getattr(getattr(p,path[0]),path[1])
    return value[path[2]] if len(path)==3 else value


def replace(p,name,value):
    path=binding(name);section=getattr(p,path[0]);field=value
    if len(path)==3:
        vals=list(getattr(section,path[1]));vals[path[2]]=value;field=tuple(vals)
    return p._replace(**{path[0]:section._replace(**{path[1]:field})})
