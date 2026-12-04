"""Explicit smooth regions of the native, discontinuous cached DIS join."""
import numpy as np
from genie_diff_scanner.models import res_em


class JoinBranches:
    def __init__(self,bound):
        self.coordinate=next((i for i,c in enumerate(bound.controls) if c.name=='Wcut'),None)
        self.bound=bound
        c=bound.fixed.inelastic.common;r=bound.fixed.inelastic.res
        lo=c.neutron_mass+c.charged_pion_mass+.001
        i=np.arange(1,300);thresholds=c.neutron_mass+np.arange(2,18)*c.charged_pion_mass
        # Spline knot crossing a multiplicity threshold, or crossing Wcut.
        events=(lo+299*(thresholds[:,None]-lo)/i[None,:]-.1).ravel()
        j=np.arange(1,299);events=np.r_[events,lo+.1*j/(299-j)]
        caps=np.asarray(r.masses)+np.minimum(np.asarray(r.nwidths)[np.asarray(res_em.INDEX)],r.nwidths[1])*np.asarray(r.widths)
        self.events=np.unique(np.r_[lo,events[events>lo],caps,c.neutron_mass+2*c.charged_pion_mass])
        self.interval=None

    def physical(self,z):
        i=self.coordinate
        return self.bound.centers[i]+self.bound.spec.free[i].scale*z[i]

    def select(self,z):
        if self.coordinate is None:return
        value=self.physical(z);j=np.searchsorted(self.events,value,side='right')
        self.raw=(self.events[j-1] if j else -np.inf,self.events[j] if j<len(self.events) else np.inf)
        self.pad=1e-10*max(1.,abs(value))
        self.interval=(self.raw[0]+self.pad,self.raw[1]-self.pad)

    def project(self,z):
        z=np.asarray(z).copy()
        if self.coordinate is not None:
            i=self.coordinate;c=self.bound.spec.free[i];center=self.bound.centers[i]
            z[i]=np.clip(z[i],(self.interval[0]-center)/c.scale,(self.interval[1]-center)/c.scale)
        return z

    def contains(self,z):
        return self.coordinate is None or self.interval[0]<=self.physical(z)<=self.interval[1]

    def neighbors(self,z):
        if self.coordinate is None:return []
        values=[];i=self.coordinate
        for side,event in [(-1,self.raw[0]),(1,self.raw[1])]:
            if not np.isfinite(event):continue
            j=np.searchsorted(self.events,event)
            adjacent=self.events[j+side] if 0<=j+side<len(self.events) else event+side*.01
            for cut in [event+side*2*self.pad,(event+adjacent)/2]:
                candidate=np.asarray(z).copy();candidate[i]=(cut-self.bound.centers[i])/self.bound.spec.free[i].scale;values.append(candidate)
        return values

    def active(self,z):
        if self.coordinate is None:return []
        cut=self.physical(z)
        if min(abs(cut-v) for v in self.interval)>1e-8:return []
        return [dict(name='Wcut native spline branch',value=float(cut),interval=list(map(float,self.raw)),
                     normal=np.eye(len(z))[self.coordinate].tolist(),interpretation='one-sided native branch constraint; not a physical prior')]
