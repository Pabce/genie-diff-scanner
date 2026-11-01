"""Developing stationary QPMDMDIS density with live QPM/BY structure functions.

Independent expression of the pinned GENIE QPMDMDISPXSec and dark branch of
QPMDISStrucFuncBase. The native SF predicate rejects anti-DM, despite the
parent's broader process predicate. Quark couplings are fixed axial constants,
not the charge XML of AhrensDMEL. Nuclear modification is algebraic, not motion.
"""
import jax.numpy as jnp
from . import dis_structure as sf
from .dis_em import r_whitlow
from ..core.contracts import Prediction,Status,Target,Current

KEYS=('DIS-CC-XSecScale','DIS-NC-XSecScale','DIS-EM-XSecScale','WeinbergAngle',
      'ZpCoupling','DarkLeftCharge','DarkRightCharge','DarkScalarCharge')


def structure_functions(grid,parameters,x,q2,*,target,hit_pdg,probe_pdg,
                        model='BY',pdf_model='BYPDF',include_r=True,
                        include_nuclear=True,use2016=False,charm_off=False,
                        hit_quark=None,assume_free_nucleon=False,
                        no_nuclear_correction=False,mass=None,constants=sf.Constants()):
    """Native dark F1...F6 with GRV98LO/BYPDF; all consumer keys retained.

    CKM, Weinberg and slow-charm controls are inactive in this selected dark
    contraction. GRV98LO/BYPDF provide identically zero charm; unsupported PDF
    providers are rejected before evaluating that inactive dependency.
    """
    if model not in ('BY','QPM') or pdf_model not in ('BYPDF','GRV98LO'):
        raise NotImplementedError('Explicit QPM/BY and GRV98LO/BYPDF required')
    if not isinstance(target,Target) or target.kind=='electron' or hit_pdg not in (2212,2112):raise ValueError('Explicit nucleon species/target required')
    if probe_pdg not in (2000010000,-2000010000):raise ValueError('Explicit dark probe required')
    if any(type(v) is not bool for v in (include_r,include_nuclear,use2016,charm_off,assume_free_nucleon,no_nuclear_correction)):raise ValueError('Discrete boolean switches required')
    if set(parameters)!={'structure','pdf'}:raise ValueError('Separate structure/PDF consumers required')
    p,pdf=parameters['structure'],parameters['pdf']
    if set(p)!=set(sf.BASE_KEYS+(sf.BY_KEYS if model=='BY' else ())):raise ValueError('Structure parameter closure mismatch')
    if set(pdf)!=set(sf.PDF_KEYS if pdf_model=='BYPDF' else ()):raise ValueError('PDF parameter closure mismatch')
    switches,_=sf._switches(hit_quark,probe_pdg,Current.NC)
    uv_s,us_s,ub_s,dv_s,ds_s,db_s,s_s,sb_s,c_s,cb_s=switches
    x,q2=map(jnp.asarray,(x,q2));m=(constants.proton_mass if hit_pdg==2212 else constants.neutron_mass) if mass is None else mass
    count=target.Z if hit_pdg==2212 else target.A-target.Z
    # Native returns before PDF/K-factor evaluation on these static branches.
    # Schema and finite-input validity stay explicit; inactive arithmetic cannot
    # turn a process zero into NaN or contaminate its reverse derivative.
    if probe_pdg==-2000010000 or count==0:
        inputs=jnp.asarray(tuple(p.values())+tuple(pdf.values())+tuple(constants)+(x,q2,m))
        valid=jnp.all(jnp.isfinite(inputs))&(x>0)&(x<=1)&(q2>0)&(m>0)&(p['Charm-Mass']>0)&(p['PDF-Q2min']>0)&(p['LowQ2CutoffF1F2']>=0)
        if pdf_model=='BYPDF':valid &= pdf['PDF-Q2min']>0
        return jnp.where(valid,jnp.zeros(6,dtype=jnp.float64),jnp.full(6,jnp.nan))
    xi=sf.scaling_variable(p,x,q2,model,constants)
    ordinary=sf.pdf_values(grid,pdf,xi,jnp.maximum(q2,p['PDF-Q2min']),pdf_model)
    if model=='BY':
        gd=(1+q2/.71)**-4;ku=(1-gd)*(q2+p['BY-Cv2U'])/(q2+p['BY-Cv1U']);kd=(1-gd)*(q2+p['BY-Cv2D'])/(q2+p['BY-Cv1D']);su=q2/(q2+p['BY-CsU']);sd=q2/(q2+p['BY-CsD'])
        ordinary*=jnp.stack((ku,kd,su,sd,sd,su))
    if hit_pdg==2112:ordinary=ordinary[jnp.array([1,0,3,2,4,5])]
    uv,dv,us,ds,s,c=ordinary
    # GL=GLp=-1, GR=GRp=1: vector couplings vanish, axial squares=4.
    f2=4*((uv_s*uv+us_s*us+c_s*c)+(dv_s*dv+ds_s*ds+s_s*s)+(ub_s*us+cb_s*c)+(db_s*ds+sb_s*s))
    nucl=sf.nuclear_factor(x,target.A) if include_nuclear and not (assume_free_nucleon or no_nuclear_correction) else 1.
    r=r_whitlow(x,q2) if include_r else 0.;rx=x if use2016 else xi;mean_mass=(constants.proton_mass+constants.neutron_mass)/2
    correction=(1+4*mean_mass**2*rx**2/jnp.maximum(q2,p['LowQ2CutoffF1F2']))/(1+r);f2*=nucl
    values=jnp.stack((f2*.5*correction/rx,f2,jnp.asarray(0.),jnp.asarray(0.),f2/rx,jnp.asarray(0.)))
    finite=jnp.all(jnp.isfinite(jnp.asarray(tuple(p.values())+tuple(pdf.values())+tuple(constants))))
    valid=finite&jnp.isfinite(x)&jnp.isfinite(q2)&(x>0)&(x<=1)&(q2>0)&jnp.isfinite(m)&(m>0)&(p['Charm-Mass']>0)&(p['PDF-Q2min']>0)&(p['LowQ2CutoffF1F2']>=0)&(xi>0)&jnp.all(jnp.isfinite(values))
    if pdf_model=='BYPDF':valid &= pdf['PDF-Q2min']>0
    count=target.Z if hit_pdg==2212 else target.A-target.Z
    return jnp.where(valid,jnp.where(probe_pdg==2000010000 and count>0,values,jnp.zeros_like(values)),jnp.nan)


def support_limits(energy,w,*,hit_mass,dark_mass,neutron_mass,photon_test_mass,epsilon,q2_min=1e-4):
    """Native DarkWLim and DarkQ2Lim_W, including endpoint offsets/sentinels."""
    e,w,m,dm=map(jnp.asarray,(energy,w,hit_mass,dark_mass));s=m*m+2*m*e+dm*dm;root=jnp.sqrt(s)
    wlo=neutron_mass+photon_test_mass;whi=root-dm;empty=whi<=wlo
    wlo=jnp.where(empty,-1.,wlo+epsilon);whi=jnp.where(empty,-1.,whi-epsilon)
    e1=(s+dm*dm-m*m)/(2*root);e3=(s+dm*dm-w*w)/(2*root)
    p1=jnp.sqrt(jnp.maximum(0.,e1*e1-dm*dm));p3=jnp.sqrt(jnp.maximum(0.,e3*e3-dm*dm));dw=((w*w-m*m)/(2*root))**2
    qlo=jnp.maximum(q2_min,jnp.maximum(0.,(p3-p1)**2-dw));qhi=jnp.maximum(0.,(p3+p1)**2-dw);qempty=qhi<qlo
    return wlo,whi,jnp.where(qempty,-1.,qlo),jnp.where(qempty,-1.,qhi)


def contract(parameters,functions,energy,x,y,*,dark_mass,mediator_mass,hit_mass,probe_pdg,velocity_mode):
    """Clipped native free dxdy contraction; structure functions supplied live."""
    if set(parameters)!=set(KEYS):raise ValueError('All eight owning XML reads required')
    if type(velocity_mode) is not int or velocity_mode not in (0,2):raise NotImplementedError('Native velocity modes0/2 required')
    if probe_pdg not in (2000010000,-2000010000):raise ValueError('Explicit dark probe required')
    p=parameters;e,x,y,dm,mz,m=map(jnp.asarray,(energy,x,y,dark_mass,mediator_mass,hit_mass));q2=2*m*e*x*y;ml2=dm*dm
    if velocity_mode==0:
        v2=(.5*(p['DarkLeftCharge']+p['DarkRightCharge']))**2;a2=(.5*(p['DarkLeftCharge']-p['DarkRightCharge']))**2;va=(.5*p['DarkLeftCharge'])**2-(.5*p['DarkRightCharge'])**2;long=(1+q2/(mz*mz))**2
        t1=8*y*((v2+a2)*x*y-(v2-(2+long)*a2)*ml2/(e*m))
        t2=4*(2*(v2+a2)*(1-y-.5*m/e*x*y)-a2*ml2/e*(2/e+y/x/m*(1-long)))
        t3=(1 if probe_pdg>0 else -1)*8*(2-y)*x*y*va;t4=16*a2*long*ml2*x*y/(e*m);t5=-8*a2*long*ml2*y/(e*m)
    else:
        s2=p['DarkScalarCharge']**2;t1=-4*s2*y*(x*y+2*ml2/(e*m));t2=2*s2*(y-2)**2;t3=t4=t5=0.
    front=p['ZpCoupling']**4/(q2+mz*mz)**2*m*e/(64*jnp.pi)*(e*e/jnp.maximum(e*e-ml2,0.))
    value=front*jnp.dot(jnp.stack((t1,t2,jnp.asarray(t3),jnp.asarray(t4),jnp.asarray(t5))),functions[:5])
    return jnp.maximum(value,0.)


def prediction(grid,parameters,energy,x,y,*,target,hit_pdg,probe_pdg,dark_mass,
               mediator_mass,hit_mass,neutron_mass,photon_test_mass,epsilon,
               velocity_mode=0,model='BY',pdf_model='BYPDF',include_r=True,
               include_nuclear=True,use2016=False,charm_off=False,hit_quark=None,
               assume_free_nucleon=False,no_nuclear_correction=False,
               constants=sf.Constants(),charm_model='AivazisCharmPXSecLO',q2_min=1e-4):
    """Ordinary stationary DarkMatter-current density with explicit consumer graph.

    The named charm child returns zero by its native weak-CC process predicate.
    Its physics parameters and the parent's weak/EM scales are inactive here.
    Other child algorithms require separate composition, not a zero substitute.
    """
    if charm_model not in ('AivazisCharmPXSecLO','SlowRsclCharmDISPXSecLO'):raise NotImplementedError('Unresolved charm subtraction child')
    if set(parameters)!={'cross_section','structure','pdf'} or set(parameters['cross_section'])!=set(KEYS):raise ValueError('Exact owning/structure/PDF consumer groups required')
    if model not in ('BY','QPM') or pdf_model not in ('BYPDF','GRV98LO'):raise NotImplementedError('Explicit implemented structure/PDF providers required')
    if set(parameters['structure'])!=set(sf.BASE_KEYS+(sf.BY_KEYS if model=='BY' else ())):raise ValueError('Structure parameter closure mismatch')
    if set(parameters['pdf'])!=set(sf.PDF_KEYS if pdf_model=='BYPDF' else ()):raise ValueError('PDF parameter closure mismatch')
    e,x,y,m,dm,mz=map(jnp.asarray,(energy,x,y,hit_mass,dark_mass,mediator_mass));p=parameters['cross_section']
    numeric=jnp.asarray(tuple(p.values())+(e,x,y,m,dm,mz,neutron_mass,photon_test_mass,epsilon,q2_min));valid=jnp.all(jnp.isfinite(numeric))&(e>=0)&(x>0)&(x<=1)&(y>0)&(y<1)&(m>0)&(dm>0)&(mz>0)&(neutron_mass>0)&(photon_test_mass>=0)&(epsilon>=0)&(q2_min>=0)
    pars=parameters['structure'];valid &= jnp.all(jnp.isfinite(jnp.asarray(tuple(pars.values())+tuple(parameters['pdf'].values())+tuple(constants))))&(pars['Charm-Mass']>0)&(pars['PDF-Q2min']>0)&(pars['LowQ2CutoffF1F2']>=0)
    if pdf_model=='BYPDF':valid &= parameters['pdf']['PDF-Q2min']>0
    se=jnp.where(valid,e,2.);sm=jnp.where(valid,m,.94);sd=jnp.where(valid,dm,.1);q2=2*sm*se*x*y;w2=sm*sm+2*sm*se*y*(1-x);w=jnp.sqrt(jnp.maximum(0.,w2));lo,hi,ql,qh=support_limits(se,w,hit_mass=sm,dark_mass=sd,neutron_mass=neutron_mass,photon_test_mass=photon_test_mass,epsilon=epsilon,q2_min=q2_min)
    active=valid&(e>dm)&(w>=lo)&(w<=hi)&(q2>=ql)&(q2<=qh)&(lo>=0)&(ql>=0)
    safe={g:{k:jnp.where(active,v,1. if k in ('PDF-Q2min','Charm-Mass','LowQ2CutoffF1F2') else .1) for k,v in parameters[g].items()} for g in ('structure','pdf')}
    functions=structure_functions(grid,safe,jnp.where(active,x,.3),jnp.where(active,q2,1.),target=target,hit_pdg=hit_pdg,probe_pdg=probe_pdg,model=model,pdf_model=pdf_model,include_r=include_r,include_nuclear=include_nuclear,use2016=use2016,charm_off=charm_off,hit_quark=hit_quark,assume_free_nucleon=assume_free_nucleon,no_nuclear_correction=no_nuclear_correction,mass=sm,constants=constants)
    raw=contract({k:jnp.where(active,v,.1) for k,v in p.items()},functions,jnp.where(active,e,2.),jnp.where(active,x,.3),jnp.where(active,y,.2),dark_mass=jnp.where(active,dm,.1),mediator_mass=jnp.where(active,mz,.3),hit_mass=sm,probe_pdg=probe_pdg,velocity_mode=velocity_mode)
    count=1 if assume_free_nucleon else target.Z if hit_pdg==2212 else target.A-target.Z;value=jnp.where(active,raw*count,0.)
    status=jnp.where(~valid,Status.INVALID_INPUT,jnp.where(~active,Status.PHYSICAL_ZERO,jnp.where(~jnp.isfinite(value),Status.UNQUALIFIED,jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK))))
    boundary=active&((w==lo)|(w==hi)|(q2==ql)|(q2==qh));gradient=jnp.where(boundary,Status.UNDEFINED_DERIVATIVE,jnp.where(status<=Status.PHYSICAL_ZERO,Status.UNQUALIFIED,status))
    return Prediction(jnp.where(valid,value,jnp.nan)[None],status[None],gradient[None],jnp.full((1,),jnp.nan))
