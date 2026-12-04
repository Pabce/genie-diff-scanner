"""MK2020 coherent resonance amplitudes, pending native qualification.

Source: GENIE b230cbdd MKSPPPXSec2020.cxx lines 836–1150 and
BaryonResUtils.cxx/SppChannel.h. GENIE Collaboration; I. Kakorin, V. Naumov,
M. Kabirnezhad, C. Andreopoulos. No incoherent resonance-rate approximation.
"""
import jax.numpy as jnp
from . import res_weak as rs, res_em
from .res_mk_background import _matrix

# Exact source spin/Clebsch-Gordon/sign conventions, native resonance order.
JR=(2,1,2,1,2,3,1,2,1,2,2,3,1,2,3,4,1,4)
CJ=(1,1,-1,1,-1,1,1,-1,-1,1,1,-1,-1,1,-1,1,-1,1)
DS=(1,1,-1,1,-1,-1,-1,1,-1,1,-1,1,-1,-1,1,1,-1,-1)
C1=(0.,1/3**.5,(2/3)**.5,-1/3**.5,-(2/3)**.5,1/3**.5,-(2/3)**.5)*2
C3=(3**.5,-(2/3)**.5,1/3**.5,(2/3)**.5,-1/3**.5,(2/3)**.5,1/3**.5)*2


def wigner(cosine,jr):
    """Native Wigner polynomial and sign reduction, shape (...,4,2,2)."""
    c=jnp.asarray(cosine);sh=jnp.sqrt((1-c)/2);ch=jnp.sqrt((1+c)/2)
    pt=(jnp.ones_like(c),3*c,7.5*c*c-1.5,17.5*c*c*c-7.5*c)
    if jr==1:d=(( -sh,ch),(jnp.zeros_like(c),jnp.zeros_like(c)))
    else:
        a,b=pt[jr-1],pt[jr-2];ratio=((1/3)**.5,(1/2)**.5,(3/5)**.5)[jr-2]
        d=((-sh*(a+b)/jr,ch*(a-b)/jr),(-0.+ch*(-ratio*a+b/ratio)/jr,-sh*(ratio*a+b/ratio)/jr))
    result=[]
    for boson in range(4):
        lamk=(-2,2,0,0)[boson];matrix=[]
        for l2 in range(2):
            row=[]
            for l1 in range(2):
                lam=lamk-(2*l1-1);mu=-(2*l2-1);sign=1
                if lam<0:
                    if abs(lam)>abs(mu):sign=(-1)**((lam-mu)//2);lam,mu=-lam,-mu
                    elif mu<0:lam,mu=-mu,-lam
                    else:sign=(-1)**((lam-mu)//2);lam,mu=mu,lam
                row.append(sign*d[(lam-1)//2][(mu+1)//2])
            matrix.append(jnp.stack(row,axis=-1))
        result.append(jnp.stack(matrix,axis=-2))
    return jnp.stack(result,axis=-3)


def single_amplitude(p,k,constants,branching,resonance,*,current,probe,hit):
    """One native complex Breit-Wigner amplitude before azimuthal phases."""
    r=resonance;w,m,q2,km,k0=(k[key] for key in ('w','m','q2','km','k0'))
    wp=w+m;d=wp*wp+q2;index=res_em.INDEX[r];lr=res_em.ORBITAL[r];jr=JR[r]
    root=jnp.sqrt(2/jnp.asarray(p['RES-Omega']));nomg=index*p['RES-Omega'];mv2=p['RES-Mv']**2
    cvfactor=1/(1+q2/(4*mv2));cv3=p['GVCAL-Cv3']*cvfactor/(1+q2/mv2)**2
    # Preserve the native zero-Cv3 singularity instead of cancelling its ratio.
    cv4=-p['GVCAL-Cv4']/jnp.asarray(p['GVCAL-Cv3'])*cv3
    cv5=p['GVCAL-Cv51']*cvfactor/(1+q2/(mv2*p['GVCAL-Cv52']))**2
    common=cv4*(w*w-m*m-q2)/(2*m*m)+cv5*(w*w-m*m+q2)/(2*m*m)
    gv3=.5/3**.5*(common+cv3*wp/m)
    gv1=-.5/3**.5*(common-cv3*(wp*m+q2)/(w*m))
    pref=jnp.sqrt(1+q2/(wp*wp))/(1+q2/(4*m*m))**(.5*index)
    gv=.5*pref*jnp.sqrt(3*gv3*gv3+gv1*gv1)
    ca5=p['RES-CA50']/(1+q2/p['RES-Ma']**2)**2
    ga=.5*3**.5*pref*(1-(w*w-q2-m*m)/(8*m*m))*ca5
    mr,wr=constants.masses[r],constants.widths[r]
    qmr0=(mr*mr-m*m+k['mpi2'])/(2*mr);qmr=jnp.sqrt(qmr0*qmr0-k['mpi2']);ratio=k['qm']/qmr
    gamma=wr*ratio**(2*lr+1)
    bw=w*jnp.sqrt(jnp.pi*branching[r]*wr/(jr*qmr))*ratio**lr/(w-mr+.5j*gamma)/m
    lam=root*km;tv=gv/(3*w*root);ta=2/(3*root)*km*ga/d
    rv=2**.5*km*wp*gv/d;ra=2**.5/6*(wp+2*nomg*w/d)*ga/w
    a=1+(w*w+q2+m*m)/(2*m*w);q=jnp.where(q2==0,1.,jnp.sqrt(q2))
    amps=[]
    for helicity in ('minus','plus'):
        e0,ez,cs=(k[key+'_'+helicity] for key in ('eps_0','eps_z','cs'))
        c=q/cs*((e0*km-ez*k0)*(1/3+k0/(a*m))+(2*w/3-q2/(a*m)+nomg/(3*a*m))*(ez+(e0*k0-ez*km)*km/k['mpi2q2']))*ga/(2*w*km)
        b=q/cs*(e0+ez*km/(a*m)+(e0*k0-ez*km)*(k0+km*km/(m*a))/k['mpi2q2'])*ga/(3*w*root*km)
        s=q/cs*(ez*k0-e0*km)*(1+q2/(m*m)-3*w/m)*gv/(6*k['km_lab']**2)
        fields=jnp.stack((-(rv-ra),-(rv+ra),-(tv-ta),-(tv+ta),s,b,c,rv,tv),axis=-1)
        hampl=rs._amplitudes('CC' if current=='CC' else 'NCp' if hit==2212 else 'NCn',r,lam,fields,jnp.sin(p['WeinbergAngle'])**2 if current=='NC' else 0.)
        amps.append(hampl)
    fm1,fp1,fm3,fp3=(amps[0][...,i] for i in range(4))
    factor=2**.5*jr*DS[r]*bw
    left=factor[...,None,None]*CJ[r]*_matrix(-fp1,-fp3,fp1,fp3)
    right=factor[...,None,None]*CJ[r]*_matrix(fm3,fm1,-fm3,-fm1)
    longitudinal=[]
    for i in range(2):
        if current=='NC' and ((probe>0)!=(i==0)):longitudinal.append(jnp.zeros_like(left));continue
        f0m,f0p=amps[i][...,4],amps[i][...,5]
        longitudinal.append((factor*km/q)[...,None,None]*_matrix(-f0p,f0m,f0p,-f0m))
    return jnp.stack((left,right,*longitudinal),axis=-3)*wigner(k['cos_theta_pion'],jr)


def amplitudes(p,k,constants,branching,*,channel,current,probe,hit,resonances):
    zero=jnp.zeros_like(k['w']+k['q2']+k['cos_theta_pion']);total=jnp.zeros(zero.shape+(4,2,2),dtype=jnp.complex128)
    for r in resonances:
        if channel in (1,8) and not rs.DELTA[r]:continue
        coefficient=C3[channel-1] if rs.DELTA[r] else C1[channel-1]
        total=total+coefficient*single_amplitude(p,k,constants,branching,r,current=current,probe=probe,hit=hit)
    return total
