"""Box and native KNO-positive-mean constraints in scaled fit coordinates."""
import numpy as np
from genie_diff_scanner.inference.projected_descent import scaled_bounds


class Constraints:
    def __init__(self,bound):
        self.lower,self.upper=scaled_bounds(bound)
        self.margin=1e-12  # numerical interior of the strict native mean > 0
        p=bound.fixed.inelastic;c=p.common
        self.threshold=c.neutron_mass+2*c.charged_pion_mass
        self.cut_center=c.wcut;self.cut_coordinate=None;self.planes=[]
        for i,(coordinate,control) in enumerate(zip(bound.spec.free,bound.controls)):
            if control.name=='Wcut':self.cut_coordinate=(i,coordinate.scale)
        for n,species in enumerate(('vp','vn')):
            normal=np.zeros(len(bound.spec.free));beta_weight=2*np.log(self.threshold)
            offset=p.dis.kno_alpha[n]+beta_weight*p.dis.kno_beta[n]
            for i,(coordinate,control) in enumerate(zip(bound.spec.free,bound.controls)):
                if control.name==f'KNO-Alpha-{species}':normal[i]=coordinate.scale
                if control.name==f'KNO-Beta-{species}':normal[i]=coordinate.scale*beta_weight
            if np.any(normal):self.planes.append(dict(name=f'KNO positive mean ({species})',normal=normal,offset=offset))

    def enabled(self,z):
        cut=self.cut_center
        if self.cut_coordinate is not None:
            i,scale=self.cut_coordinate;cut+=scale*z[i]
        return cut>self.threshold

    def project(self,z):
        z=np.clip(np.asarray(z),self.lower,self.upper)
        if not self.enabled(z):return z
        # The two species planes have disjoint coordinates, so these exact
        # box/half-space projections do not disturb one another.
        for plane in self.planes:
            a=plane['normal'];b=plane['offset']
            if float(a@z+b)>=self.margin:continue
            origin=z.copy();lo=0.;hi=max(1.,(self.margin-b-a@z)/(a@a))
            def at(lam):return np.clip(origin+lam*a,self.lower,self.upper)
            for _ in range(100):
                if float(a@at(hi)+b)>=self.margin:break
                hi*=2
            else:raise ValueError('No feasible KNO mean inside fit bounds')
            for _ in range(60):
                mid=(lo+hi)/2
                if float(a@at(mid)+b)>=self.margin:hi=mid
                else:lo=mid
            z=at(np.nextafter(hi,np.inf))
        return z

    def gradient_mapping(self,z,g):return np.asarray(z)-self.project(np.asarray(z)-np.asarray(g))

    def active(self,z):
        if not self.enabled(z):return []
        return [dict(name=p['name'],value=float(p['normal']@z+p['offset']),margin=self.margin,normal=p['normal'].tolist())
                for p in self.planes if p['normal']@z+p['offset']-self.margin<1e-9]

    def receipt(self):
        return dict(mean_margin=self.margin,activation_Wcut_GeV=self.threshold,
                    planes=[dict(name=p['name'],normal=p['normal'].tolist(),offset=p['offset']) for p in self.planes])
