"""Piecewise-smooth fit regions for native joining and the MEC energy shift."""
import numpy as np
from genie_diff_scanner.inference.join_branches import JoinBranches


class TensorShiftBranches(JoinBranches):
    def __init__(self, bound, q0_knots, energy_transfers):
        self.bound=bound
        self.coordinate=next((i for i,c in enumerate(bound.controls)
                              if c.name=='RFG-NucRemovalE@Pdg=1000060120'),None)
        # Native MEC samples x=q0+2*Eb. Merge roundoff-equivalent events,
        # retaining the native piecewise-linear interpolation without smoothing.
        events=(np.asarray(q0_knots)[None,:]-np.asarray(energy_transfers)[:,None]).ravel()/2
        self.events=np.unique(np.round(events,12))
        self.interval=None

    def select(self,z):
        if self.coordinate is None:return
        value=self.physical(z);j=np.searchsorted(self.events,value,side='right')
        self.raw=(self.events[j-1] if j else -np.inf,self.events[j] if j<len(self.events) else np.inf)
        self.pad=1e-11
        self.interval=(self.raw[0]+self.pad,self.raw[1]-self.pad)

    def active(self,z):
        if self.coordinate is None:return []
        value=self.physical(z)
        if min(abs(value-v) for v in self.interval)>1e-9:return []
        return [dict(name='C12 MEC interpolation branch',value=float(value),interval=list(map(float,self.raw)),
                     normal=np.eye(len(z))[self.coordinate].tolist(),
                     interpretation='one-sided tensor interpolation region; not a physical prior')]


class SmoothBranches:
    def __init__(self,bound,model,points):
        self.branches=[JoinBranches(bound),TensorShiftBranches(bound,np.asarray(model.mec.inclusive.q0),
                                                               np.asarray(points)[:,0]-np.asarray(points)[:,1])]
        self.bound=bound

    @property
    def raw(self):return self.branches[0].raw

    def select(self,z):
        for branch in self.branches:branch.select(z)

    def project(self,z):
        for branch in self.branches:z=branch.project(z)
        return z

    def contains(self,z):return all(b.contains(z) for b in self.branches)

    def active(self,z):return [a for b in self.branches for a in b.active(z)]

    def neighbors(self,z):return [v for b in self.branches if b.active(z) for v in b.neighbors(z)]

    def physical(self,z):return self.branches[0].physical(z)

    def fd_step(self,i,h):
        for b in self.branches:
            if b.coordinate==i:h=min(h,.1*(b.interval[1]-b.interval[0])/self.bound.spec.free[i].scale)
        return h
