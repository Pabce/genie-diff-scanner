"""BY structure functions using an exact, live-Q2 GRV98 slice.

Only the PDF lookup is specialized. Every BY and F1/F2 correction parameter
remains live, and the supplied slice must be prepared from max(q2,PDF-Q2min)
inside the same differentiated graph. The general DIS model remains the
independent implementation/reference.
"""
import jax.numpy as jnp
from genie_diff_scanner.assets.grv98_slice import evaluate
from genie_diff_scanner.models.dis_em import scaling_variable,r_whitlow


def structure_functions_sliced(sliced,p,c,x,q2,neutron):
    xi=scaling_variable(p,c,x,q2)
    uv,dv,us,ds,ss,_=evaluate(sliced,xi)
    delta=p.x0+p.x1*xi+p.x2*xi*xi
    rv=uv/jnp.where(uv+dv!=0,uv+dv,1.)
    rs=us/jnp.where(us+ds!=0,us+ds,1.)
    uv,dv=uv/(1+delta*rv),(dv+uv*delta)/(1+delta*rv)
    us,ds=us/(1+delta*rs),(ds+us*delta)/(1+delta*rs)
    gd2=(1+q2/.71)**(-4)
    uv*=(1-gd2)*(q2+p.cv2_u)/(q2+p.cv1_u)
    dv*=(1-gd2)*(q2+p.cv2_d)/(q2+p.cv1_d)
    us*=q2/(q2+p.cs_u);ds*=q2/(q2+p.cs_d);ss*=q2/(q2+p.cs_d)
    u=jnp.where(neutron,dv+2*ds,uv+2*us);d=jnp.where(neutron,uv+2*us,dv+2*ds)
    f2=(4*u+d+2*ss)/9
    mn=(c.proton_mass+c.neutron_mass)/2
    correction=(1+4*mn*mn*xi*xi/jnp.maximum(q2,p.f1f2_q2_min))/(1+r_whitlow(x,q2))
    return f2*correction/(2*xi),f2,f2/xi
