"""MK2020 nonresonant helicity equations, pending native qualification.

Source: pinned GENIE MKSPPPXSec2020.cxx, background block (lines 213–834).
GENIE Collaboration; I. Kakorin, V. Naumov, M. Kabirnezhad, C. Andreopoulos.
Amplitudes retain vector/axial relative signs and the native NC isoscalar terms.
Last axes are (boson LEFT, RIGHT, MINUS0, PLUS0), final spin, initial spin;
spin order is MINUS, PLUS. Azimuthal phases are applied by the caller.
"""
import jax.numpy as jnp

SQRT2=2.**.5


def vector_coefficients(channel,m,s,u,t,qk,cut,g_a,f_pi,f1,f2):
    """V1,V2,V3,V4,V5; f1 and f2 are native half-normalized CC factors."""
    a=g_a*cut/f_pi;zero=jnp.zeros_like(s)
    if channel in (1,8):
        v1=a*SQRT2*(2*m*f1/u+f2/m);v2=a*SQRT2*2*m*f1/u/qk;v3=a*SQRT2*2*f2/u;v4=-v3;v5=a*SQRT2*m*(2*f1)/t/qk
    elif channel in (3,10):
        v1=a*SQRT2*(2*m*f1/s+f2/m);v2=a*SQRT2*2*m*f1/s/qk;v3=-a*SQRT2*2*f2/s;v4=v3;v5=-a*SQRT2*m*(2*f1)/t/qk
    elif channel in (2,9):
        v1=a*2*m*f1*(1/s-1/u);v2=v1/qk;v3=-a*2*f2*(1/s+1/u);v4=-a*2*f2*(1/s-1/u);v5=-a*2*m*(2*f1)/t/qk
    elif channel in (4,6,11,13):
        v1=a*m*(f1*(1/u+1/s)+f2/(m*m));v2=a*m*f1*(1/u+1/s)/qk;v3=a/2*f2*(1/u-1/s);v4=-a/2*f2*(1/u+1/s);v5=zero
    elif channel in (5,7,12,14):
        sign=-1 if channel in (5,12) else 1
        v1=sign*a/SQRT2*2*m*f1*(1/u-1/s);v2=v1/qk;v3=sign*a/SQRT2*f2*(1/u+1/s);v4=-sign*a/SQRT2*f2*(1/u-1/s);v5=sign*a/SQRT2*2*m*(2*f1)/t/qk
    else:raise ValueError('Unknown SPP channel')
    return v1,v2,v3,v4,v5


def electromagnetic_coefficients(channel,m,s,u,qk,cut,g_a,f_pi,f1,f2):
    """Native NC isoscalar EM factors (half-normalized MKFFEM)."""
    a=g_a*cut/f_pi;zero=jnp.zeros_like(s)
    if channel in (4,6,11,13):
        a*=(-1 if channel in (4,11) else 1)/SQRT2
        v1=a*m*(f1*(1/u+1/s)+f2/(m*m))
    elif channel in (5,7,12,14):v1=a*m*(f1*(1/u+1/s)+f2/(2*m*m))
    else:raise ValueError('NC channel required')
    return v1,a*m*f1*(1/u+1/s)/qk,a/2*f2*(1/u-1/s),-a/2*f2*(1/u+1/s),zero


def vector_isobar(k,coefficients):
    v1,v2,v3,v4,v5=coefficients
    w,m,q2,q0,k0,qk=(k[key] for key in ('w','m','q2','q0','k0','qk'))
    wp,wm=w+m,w-m;v25=wp*wm*v2-q2*v5
    f1=v1+qk*(v3-v4)/wm+wm*v4;f2=-v1+qk*(v3-v4)/wp+wp*v4
    f3=v3-v4+v25/wp;f4=v3-v4-v25/wm
    common=qk*(wp*wp+q2+2*w*wm)*v2/(2*w)
    f5=(wp*wp+q2)*(v1+wm*v4)/(2*w)+(wp*q0-qk)*(v3-v4)+q0*v25-k0*qk*v5-common
    f6=-(wm*wm+q2)*(v1-wp*v4)/(2*w)+(wm*q0-qk)*(v3-v4)-q0*v25+k0*qk*v5+common
    return tuple(a*b/(2*m) for a,b in zip(k['vector_factors'],(f1,f2,f3,f4,f5,f6)))


def axial_coefficients(channel,k,cut,f_pi,fa,frho):
    m,s,u,mpi2q2=(k[key] for key in ('m','s','u','mpi2q2'));a=cut/f_pi;zero=jnp.zeros_like(s)
    if channel in (1,8):
        a1=-SQRT2*a*m*fa/u;a3=-a1;a4=a/SQRT2*(fa+frho)/m;a7=SQRT2*a*m*fa/mpi2q2;a8=-a/SQRT2*(fa*(1+4*m*m/u)+frho)/mpi2q2
    elif channel in (3,10):
        a1=SQRT2*a*m*fa/s;a3=a1;a4=-a/SQRT2*(fa+frho)/m;a7=SQRT2*a*m*fa/mpi2q2;a8=a/SQRT2*(fa*(1+4*m*m/s)+frho)/mpi2q2
    elif channel in (2,9):
        a1=a*m*fa*(1/u+1/s);a3=-a*m*fa*(1/u-1/s);a4=-a*(fa+frho)/m;a7=zero;a8=a*(frho+fa*(1+2*m*m*(1/u+1/s)))/mpi2q2
    elif channel in (4,6,11,13):
        a1=-a*m*fa*(1/u-1/s)/2;a3=a*m*fa*(1/u+1/s)/2;a4=zero;a7=a*m*fa/mpi2q2;a8=zero
    elif channel in (5,7,12,14):
        sign=1 if channel in (5,12) else -1
        a1=sign*a/SQRT2*m*fa*(1/u+1/s);a3=-sign*a/SQRT2*m*fa*(1/u-1/s);a4=-sign*a/SQRT2*(fa+frho)/m;a7=zero;a8=a/SQRT2*(frho+fa*(1+2*m*m*(1/u+1/s)))/mpi2q2
    else:raise ValueError('Unknown SPP channel')
    return a1,a3,a4,a7,a8


def axial_isobar(k,coefficients):
    a1,a3,a4,a7,a8=coefficients
    w,m,q2,q0,k0,qk,km,p10,mpi2=(k[key] for key in ('w','m','q2','q0','k0','qk','km','p10','mpi2'))
    wp,wm=w+m,w-m;delta=k0*(q0*k0-qk)/(km*km)
    g1=wp*a1-m*a4;g2=-wm*a1-m*a4;g3=a1-a3;g4=-g3
    g5=(delta+(wp*wp-mpi2)/(2*w)+2*w*k0*wp/(wm*wm+q2))*a1+(q0-delta)*a3-m*wm*a4/(p10-m)
    g6=-(delta+(wm*wm-mpi2)/(2*w)+2*w*k0*wm/(wp*wp+q2))*a1-(q0-delta)*a3-m*wp*a4/(p10+m)
    g7=(wp*wp-mpi2)*a1/(2*w)+q0*a3-m*a4+k0*a7+wp*k0*a8
    g8=-(wm*wm-mpi2)*a1/(2*w)-q0*a3-m*a4-k0*a7+wm*k0*a8
    return tuple(a*b/(2*m) for a,b in zip(k['axial_factors'],(g1,g2,g3,g4,g5,g6,g7,g8)))


def _matrix(mm,mp,pm,pp):
    return jnp.stack((jnp.stack((mm,mp),axis=-1),jnp.stack((pm,pp),axis=-1)),axis=-2)


def helicity(k,isobar,*,axial,current,probe):
    """Real phi=0 amplitudes; both scalar boson modes remain separate."""
    f1,f2,f3,f4,f5,f6=isobar[:6];sn,ch,sh=(k[key] for key in ('sin_theta','cos_half','sin_half'))
    a=sn*ch*(f3+f4)/SQRT2;b=sn*sh*(f3-f4)/SQRT2
    c=SQRT2*(ch*(f1-f2)-.5*sn*sh*(f3-f4));d=SQRT2*(sh*(f1+f2)+.5*sn*ch*(f3+f4))
    if axial:left=_matrix(d,b,c,a);right=_matrix(-a,c,b,-d)
    else:left=_matrix(-d,-b,c,a);right=_matrix(a,-c,b,-d)
    longitudinal=[]
    for sign in ('minus','plus'):
        if current=='NC' and ((probe>0)!=(sign=='minus')):longitudinal.append(jnp.zeros_like(left));continue
        ez,e0,cs=(k[key+'_'+sign] for key in ('eps_z','eps_0','cs'))
        km,k0=k['km'],k['k0']
        if axial:
            f7,f8=isobar[6:];u=(km*ez*(f5+f6)+(k0*e0-km*ez)*(f7+f8))/(k0*cs);v=(km*ez*(f5-f6)+(k0*e0-km*ez)*(f7-f8))/(k0*cs)
            longitudinal.append(_matrix(ch*u,sh*v,-sh*v,ch*u))
        else:
            factor=(k0*ez-km*e0)/cs;u=factor*(f5+f6);v=factor*(f5-f6)
            longitudinal.append(_matrix(-ch*u,-sh*v,-sh*v,ch*u))
    return jnp.stack((left,right,*longitudinal),axis=-3)


def amplitudes(parameters,k,*,channel,current,probe,cc_ff,em_ff=None):
    """Return V-A background before common azimuthal phases."""
    p=parameters;w,m=k['w'],k['m'];g_a=-p['QEL-FA0']
    poly=p['MK-NonResBkg-V0']+w*(p['MK-NonResBkg-V1']+w*(p['MK-NonResBkg-V2']+w*p['MK-NonResBkg-V3']))
    cut=jnp.where(w<p['MK-NonResBkg-VWmin'],1.,jnp.where(w<p['MK-NonResBkg-VWmax'],poly,0.))
    f1,f2,fa=cc_ff
    v=vector_coefficients(channel,m,k['s'],k['u'],k['t'],k['qk'],cut,g_a,p['MK-fPi'],f1/2,f2/2)
    vector=helicity(k,vector_isobar(k,v),axial=False,current=current,probe=probe)
    if current=='NC':
        e=electromagnetic_coefficients(channel,m,k['s'],k['u'],k['qk'],cut,g_a,p['MK-fPi'],em_ff[0]/2,em_ff[1]/2)
        iso=helicity(k,vector_isobar(k,e),axial=False,current=current,probe=probe)
        sin2=jnp.sin(p['WeinbergAngle'])**2;vector=(1-2*sin2)*vector-4*sin2*iso
    frho=p['MK-Frho0']/(1-(k['t']+k['mpi2'])/p['Mass-rho770']**2)
    ga=axial_isobar(k,axial_coefficients(channel,k,cut,p['MK-fPi'],fa,frho))
    if current=='NC':
        gs=.15*(SQRT2 if channel in (5,7,12,14) else 1.)
        gsa=gs/g_a*fa;factor=g_a*cut/p['MK-fPi']/SQRT2*m*gsa
        if channel in (6,13):factor=-factor
        a1=factor*(1/k['u']-1/k['s']);a3=-factor*(1/k['u']+1/k['s']);z=jnp.zeros_like(a1)
        iso=axial_isobar(k,(a1,a3,z,z,z));ga=tuple(a-b for a,b in zip(ga,iso))
    return vector-helicity(k,ga,axial=True,current=current,probe=probe)
