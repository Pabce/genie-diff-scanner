"""General QPM/Bodek-Yang structure functions with explicit GRV98 assets.

Independent expression of the pinned GENIE QPMDISStrucFuncBase/BYStrucFunc/
BYPDF contracts by the GENIE Collaboration (adapted there from NeuGEN).
This is the dimensionless structure-function layer, not a DIS cross section.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from genie_diff_scanner.assets.grv98 import evaluate as grv98
from genie_diff_scanner.core.contracts import Current,Target
from genie_diff_scanner.models.dis_em import r_whitlow

BASE_KEYS=('CKM-Vcd','CKM-Vcs','CKM-Vud','CKM-Vus','Charm-Mass','PDF-Q2min','LowQ2CutoffF1F2','WeinbergAngle')
BY_KEYS=('BY-A','BY-B','BY-CsU','BY-CsD','BY-Cv1U','BY-Cv2U','BY-Cv1D','BY-Cv2D')
PDF_KEYS=('BY-X0','BY-X1','BY-X2','PDF-Q2min')


class Constants(NamedTuple):
    proton_mass:float=.938272081
    neutron_mass:float=.939565413
    lightest_charm_hadron_mass:float=1.870


def nuclear_factor(x,a):
    """Native experimental-x correction: free, deuterium and A>2 branches."""
    xv=jnp.minimum(.75,jnp.asarray(x))
    first=.985*(1+.422*xv-2.745*xv**2+7.570*xv**3-10.335*xv**4+5.422*xv**5)
    second=1.096-.364*xv-.278*jnp.exp(-21.94*xv)+2.722*xv**14.417
    return (first if a>=2 else jnp.ones_like(xv))*(second if a>2 else 1.)


def scaling_variable(p,x,q2,model,constants):
    if model=='QPM':return x
    return 2*x*(q2+p['BY-B'])/(q2*(1+jnp.sqrt(1+(2*constants.proton_mass*x)**2/q2))+2*p['BY-A']*x)


def pdf_values(grid,p,x,q2,model):
    """Return x times (uval,dval,usea,dsea,strange,charm); GRV98 charm is zero.

    The existing GRV98 asset reader's sixth output is gluon, not charm.
    Independent PDF-Q2min belongs to the BYPDF consumer and is not silently
    identified with the structure-function consumer's equally named control.
    """
    if model=='BYPDF':q2=jnp.where(jnp.abs(q2)<p['PDF-Q2min'],p['PDF-Q2min'],q2)
    uv,dv,us,ds,s,_=grv98(grid,x,q2)
    if model=='BYPDF':
        delta=p['BY-X0']+p['BY-X1']*x+p['BY-X2']*x*x
        rv=jnp.where(uv+dv==0,0.,uv/jnp.where(uv+dv==0,1.,uv+dv))
        rs=jnp.where(us+ds==0,0.,us/jnp.where(us+ds==0,1.,us+ds))
        uv,dv=uv/(1+delta*rv),(dv+uv*delta)/(1+delta*rv)
        us,ds=us/(1+delta*rs),(ds+us*delta)/(1+delta*rs)
    return jnp.stack((uv,dv,us,ds,s,jnp.asarray(0.,dtype=jnp.float64)))


def _switches(hit_quark,probe,current):
    choices=((2,False),(2,True),(-2,True),(1,False),(1,True),(-1,True),(3,True),(-3,True),(4,True),(-4,True))
    if hit_quark is None:return (1.,)*10,True
    if not isinstance(hit_quark,tuple) or len(hit_quark)!=2 or not isinstance(hit_quark[1],bool):
        raise ValueError('Hit quark must be a discrete (PDG, sea_bool) pair')
    if hit_quark not in choices:raise ValueError('Unsupported quark/sea selection')
    q=hit_quark[0]
    allowed=not (current==Current.CC and ((probe>0 and q in (2,4,-1,-3)) or (probe<0 and q in (-2,-4,1,3))))
    return tuple(float(k==hit_quark) for k in choices),allowed


def structure_functions(grid,parameters,x,q2,*,target:Target,hit_pdg,probe_pdg,current,
                        model='BY',pdf_model='BYPDF',include_r=True,include_nuclear=True,
                        use2016=False,charm_off=False,hit_quark=None,assume_free_nucleon=False,
                        no_nuclear_correction=False,mass=None,constants=Constants()):
    """Dimensionless native F1...F6 for one scalar (x,Q²) point.

    Batch with vmap. Nuclear factors are the native algebraic modification,
    not a momentum/removal-energy fold. The fixed GRV98 asset is explicit.
    """
    if model not in ('BY','QPM') or pdf_model not in ('GRV98LO','BYPDF'):
        raise NotImplementedError('Only explicit QPM/BY with GRV98LO/BYPDF is implemented')
    if current not in (Current.CC,Current.NC,Current.EM):raise ValueError('Explicit CC/NC/EM current required')
    probes=(11,-11,13,-13,15,-15) if current==Current.EM else (12,-12,14,-14,16,-16)
    if probe_pdg not in probes or hit_pdg not in (2212,2112) or target.kind=='electron':raise ValueError('Unsupported probe or target')
    if any(not isinstance(v,bool) for v in (include_r,include_nuclear,use2016,charm_off,assume_free_nucleon,no_nuclear_correction)):
        raise ValueError('Model switches are discrete booleans')
    if set(parameters)!= {'structure','pdf'}:raise ValueError('Separate structure and PDF consumer parameters required')
    p,pdf=parameters['structure'],parameters['pdf']
    if set(p)!=set(BASE_KEYS+(BY_KEYS if model=='BY' else ())):raise ValueError('Structure parameter closure mismatch')
    if set(pdf)!=set(PDF_KEYS if pdf_model=='BYPDF' else ()):raise ValueError('PDF parameter closure mismatch')
    switches,allowed=_switches(hit_quark,probe_pdg,current)
    uv_s,us_s,ub_s,dv_s,ds_s,db_s,s_s,sb_s,c_s,cb_s=switches
    x,q2=map(jnp.asarray,(x,q2));m=(constants.proton_mass if hit_pdg==2212 else constants.neutron_mass) if mass is None else mass
    xi=scaling_variable(p,x,q2,model,constants)
    xc=xi*(1+p['Charm-Mass']**2/q2)
    w2=m*m+q2*(1/xi-1)
    above=(xc<1)&(w2>(m+constants.lightest_charm_hadron_mass)**2)
    charm=above&~jnp.asarray(charm_off)&(xc>=0)
    qpdf=jnp.maximum(q2,p['PDF-Q2min'])
    ordinary=pdf_values(grid,pdf,xi,qpdf,pdf_model)
    # Native CalcPDFs does not evaluate the slow PDF on the inactive branch.
    # Neutralize its inputs as well: vmap lowers cond to select, whose inactive
    # arithmetic must remain finite for reverse-mode products.
    slow_pdf={k:jnp.where(charm,v,1. if k=='PDF-Q2min' else 0.) for k,v in pdf.items()}
    slow=jax.lax.cond(charm,
        lambda _:pdf_values(grid,slow_pdf,jnp.where(charm,xc,.5),qpdf,pdf_model),
        lambda _:jnp.zeros(6,dtype=jnp.float64),operand=None)
    if model=='BY':
        gd=(1+q2/.71)**-4
        ku=(1-gd)*(q2+p['BY-Cv2U'])/(q2+p['BY-Cv1U'])
        kd=(1-gd)*(q2+p['BY-Cv2D'])/(q2+p['BY-Cv1D'])
        su=q2/(q2+p['BY-CsU']);sd=q2/(q2+p['BY-CsD'])
        factors=jnp.stack((ku,kd,su,sd,sd,su));ordinary*=factors;slow*=factors
    if hit_pdg==2112:
        ordinary=ordinary[jnp.array([1,0,3,2,4,5])];slow=slow[jnp.array([1,0,3,2,4,5])]
    uv,dv,us,ds,s,c=ordinary;uvc,dvc,usc,dsc,sc,cc=slow
    if current==Current.CC:
        ud,us2,cd,cs=(p[k]**2 for k in ('CKM-Vud','CKM-Vus','CKM-Vcd','CKM-Vcs'))
        if probe_pdg>0:
            qu=(dv_s*dv+ds_s*ds)*ud+s_s*s*us2+(dv_s*dvc+ds_s*dsc)*cd+s_s*sc*cs
            qb=ub_s*us*(ud+us2)+cb_s*cc*(cd+cs)
        else:
            qu=(uv_s*uv+us_s*us)*(ud+us2)+c_s*cc*(cd+cs)
            qb=db_s*dsc*cd+db_s*ds*ud+sb_s*s*us2+sb_s*sc*cs
        f2=2*(qu+qb);xf3=2*(qu-qb)
    elif current==Current.NC:
        s2=jnp.sin(p['WeinbergAngle'])**2
        gvu=.5-4/3*s2;gau=.5*(1 if probe_pdg>0 else -1)
        gvd=-.5+2/3*s2;gad=-.5*(1 if probe_pdg>0 else -1)
        u=uv_s*uv+us_s*us+c_s*c;d=dv_s*dv+ds_s*ds+s_s*s
        ub=ub_s*us+cb_s*c;db=db_s*ds+sb_s*s
        f2=(u+ub)*(gvu*gvu+gau*gau)+(d+db)*(gvd*gvd+gad*gad)
        xf3=(u-ub)*2*gvu*gau+(d-db)*2*gvd*gad
    else:
        f2=4/9*(uv_s*uv+(us_s+ub_s)*us)+1/9*(dv_s*dv+(ds_s+db_s)*ds+(s_s+sb_s)*s)
        xf3=jnp.asarray(0.)
    nucl=nuclear_factor(x,target.A) if include_nuclear and not (assume_free_nucleon or no_nuclear_correction) else 1.
    r=r_whitlow(x,q2) if include_r else 0.
    relation_x=x if use2016 else xi
    mean_mass=(constants.proton_mass+constants.neutron_mass)/2
    correction=(1+4*mean_mass**2*relation_x**2/jnp.maximum(q2,p['LowQ2CutoffF1F2']))/(1+r)
    f2*=nucl;f1=f2*.5*correction/relation_x;f3=nucl*xf3/relation_x;f5=f2/relation_x
    values=jnp.stack((f1,f2,f3,jnp.asarray(0.),f5,jnp.asarray(0.)))
    finite=jnp.all(jnp.isfinite(jnp.asarray(tuple(p.values())+tuple(pdf.values())+tuple(constants))))
    valid=(finite&jnp.isfinite(x)&jnp.isfinite(q2)&(x>0)&(x<=1)&(q2>0)&jnp.isfinite(m)&(m>0)
           &(p['Charm-Mass']>0)&(p['PDF-Q2min']>0)&(p['LowQ2CutoffF1F2']>=0)&(xi>0)&jnp.all(jnp.isfinite(values)))
    if pdf_model=='BYPDF':valid&=pdf['PDF-Q2min']>0
    count=target.Z if hit_pdg==2212 else target.A-target.Z
    return jnp.where(valid,jnp.where(allowed and count>0,values,jnp.zeros_like(values)),jnp.nan)
