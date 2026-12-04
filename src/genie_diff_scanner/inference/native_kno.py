"""Conservative numerical domain for the unmodified GENIE KNO calculation.

This is an implementation-compatibility constraint, not a physics prior.
It covers continuous W intervals, so moving cache knots cannot evade it.
The standalone log-normalized kernel is unchanged.
"""
from dataclasses import dataclass, asdict
import math
import numpy as np
from genie_diff_scanner.inference.projected_descent import scaled_bounds


@dataclass(frozen=True)
class Policy:
    # G21 KNO2PYTHIA-Wmax; callers must supply their resolved tune's value.
    hadronization_wmax: float = 3.0
    cache_extension: float = .1
    gamma_argument_max: float = 160.
    log_margin: float = 32.
    projection_interior: float = 1e-10
    # The locked AGKYLowW2019 reads an uninitialized fForceNeuGenLimit.
    # Keep suppression below the first W where its possible cap of 10 differs
    # from 18. Above Wcut both normalized histograms integrate to one.
    legacy_multiplicity_limit: int = 10
    legacy_threshold_margin: float = 1e-8

    def __post_init__(self):
        if not all(math.isfinite(x) for x in asdict(self).values()):
            raise ValueError('Finite compatibility policy required')
        if not (self.hadronization_wmax > 0 and self.cache_extension >= 0 and
                2 < self.gamma_argument_max <= 160 and self.log_margin >= 16 and
                self.log_margin < 100 and self.projection_interior > 0 and
                type(self.legacy_multiplicity_limit) is int and self.legacy_multiplicity_limit == 10 and
                0 < self.legacy_threshold_margin < 1e-4):
            raise ValueError('Unsupported compatibility policy')


class NativeKNOConstraints:
    """Coupled alpha/beta/Levy/Wcut constraints with scaled-coordinate projection.

    The linear mean planes imply x=1+c*n/<n> <= 160 throughout each
    multiplicity interval. Additional interval bounds certify the native
    exp, pow, multiplication, Gamma, division and histogram normalization.
    Those additional checks are feasibility gates, never a soft penalty.
    """
    def __init__(self, bound, policy=Policy()):
        self.bound, self.policy = bound, policy
        self.lower, self.upper = scaled_bounds(bound)
        self.centers = np.asarray(bound.centers)
        self.scales = np.asarray([c.scale for c in bound.spec.free])
        self.coordinates = {c.name: i for i, c in enumerate(bound.controls)}
        self.p = bound.fixed.inelastic
        self.legacy_threshold = float(self.p.common.neutron_mass +
                                      policy.legacy_multiplicity_limit*self.p.common.charged_pion_mass)
        self.maximum_wcut = self.legacy_threshold-policy.legacy_threshold_margin
        if 'Wcut' in self.coordinates:
            i=self.coordinates['Wcut']
            self.upper[i]=min(self.upper[i],(self.maximum_wcut-self.centers[i])/self.scales[i])
            if self.lower[i]>self.upper[i]:raise ValueError('Wcut bounds exclude the stable native AGKY domain')
        self.log_lo = math.log(np.finfo(float).tiny) + policy.log_margin
        self.log_hi = math.log(np.finfo(float).max) - policy.log_margin

    def inputs(self, z):
        physical = self.centers + self.scales*np.asarray(z)
        def read(name, default):
            return float(physical[self.coordinates[name]]) if name in self.coordinates else float(default)
        cut = read('Wcut', self.p.common.wcut)
        species = [(read(f'KNO-Alpha-{s}', self.p.dis.kno_alpha[i]),
                    read(f'KNO-Beta-{s}', self.p.dis.kno_beta[i]),
                    read(f'KNO-LevyC-{s}', self.p.dis.levy_c[i]))
                   for i, s in enumerate(('vp', 'vn'))]
        return cut, species

    def intervals(self, cut):
        c = self.p.common
        top = max(self.policy.hadronization_wmax, cut+self.policy.cache_extension)
        result = []
        for n in range(3, 19):
            lo = c.neutron_mass + (n-1)*c.charged_pion_mass
            if lo > top: break
            hi = min(top, c.neutron_mass+n*c.charged_pion_mass) if n < 18 else top
            result.append((n, float(lo), float(hi)))
        return result

    def planes(self, z):
        cut, _ = self.inputs(z)
        result = []
        for k, s in enumerate(('vp', 'vn')):
            for n, lo, hi in self.intervals(cut):
                for w in sorted({lo, hi}):
                    weights = {f'KNO-Alpha-{s}': 1.5,
                               f'KNO-Beta-{s}': 3*math.log(w),
                               f'KNO-LevyC-{s}': -n/(self.policy.gamma_argument_max-1)}
                    normal = np.zeros(len(z))
                    for name, weight in weights.items():
                        if name in self.coordinates:
                            i = self.coordinates[name]; normal[i] = weight*self.scales[i]
                    offset = (1.5*self.p.dis.kno_alpha[k] + 3*math.log(w)*self.p.dis.kno_beta[k]
                              - n*self.p.dis.levy_c[k]/(self.policy.gamma_argument_max-1))
                    result.append(dict(name=f'GENIE KNO mean ({s}, n={n}, W={w:.10g})',
                                       normal=normal, offset=float(offset), W=w, species=k, n=n))
        return result

    def project(self, z):
        """Dykstra projection on the box and mean half-spaces at proposed Wcut.

        KNO coordinates move jointly; Wcut and unrelated coordinates stay as
        proposed (subject to their boxes). A failed extra arithmetic gate is
        handled by line-search backtracking, not by changing physics values.
        """
        if 'Wcut' not in self.coordinates and self.p.common.wcut>self.maximum_wcut:
            raise ValueError('Fixed Wcut exceeds the stable native AGKY legacy-cap domain')
        z = np.clip(np.asarray(z, dtype=float), self.lower, self.upper)
        planes = self.planes(z)
        normals = np.array([p['normal'] for p in planes])
        offsets = np.array([p['offset'] for p in planes]) - self.policy.projection_interior
        norms = np.sum(normals*normals, axis=1)
        if np.any((norms == 0) & (offsets < 0)):
            raise ValueError('Fixed KNO coefficients violate the native numerical domain')
        keep = norms > 0
        normals, offsets, norms = normals[keep], offsets[keep], norms[keep]
        if np.all(normals@z+offsets >= 0): return z
        corrections = np.zeros((len(normals)+1, len(z)))
        for _ in range(1000):
            previous = z.copy()
            for i, (normal, offset, norm) in enumerate(zip(normals, offsets, norms)):
                y = z+corrections[i]
                z = y+max(0., -(normal@y+offset))/norm*normal
                corrections[i] = y-z
            y = z+corrections[-1]; z = np.clip(y, self.lower, self.upper)
            corrections[-1] = y-z
            if np.max(abs(z-previous)) < 1e-12 and np.all(normals@z+offsets >= -1e-13):
                return z
        raise ValueError('Native compatibility projection did not converge within fit bounds')

    def check(self, z):
        z = np.asarray(z, dtype=float)
        if np.isfinite(z).all() and self.inputs(z)[0]>self.maximum_wcut:
            return dict(passed=False,reason='Wcut exceeds stable native AGKY legacy-cap domain',minimum_margin=self.maximum_wcut-self.inputs(z)[0])
        if not np.isfinite(z).all() or np.any(z < self.lower) or np.any(z > self.upper):
            return dict(passed=False, reason='fit bounds or nonfinite coordinates', minimum_margin=None)
        cut, species = self.inputs(z)
        worst = (math.inf, '')
        def require(margin, name):
            nonlocal worst
            if not math.isfinite(margin): margin = -math.inf
            if margin < worst[0]: worst = (float(margin), name)
        for k, (a, b, c) in enumerate(species):
            if not all(map(math.isfinite, (a,b,c))) or c <= 0:
                return dict(passed=False, reason='invalid KNO coefficients', minimum_margin=None)
            for n, lo, hi in self.intervals(cut):
                means = [1.5*(a+2*b*math.log(w)) for w in (lo,hi)]
                mlo, mhi = min(means), max(means)
                tag = f'{("vp", "vn")[k]} n={n} W=[{lo:.8g},{hi:.8g}]'
                if not math.isfinite(mhi) or mlo <= 0:
                    return dict(passed=False, reason='nonpositive/nonfinite mean: '+tag, minimum_margin=None)
                xlo, xhi = 1+2*c/mhi, 1+n*c/mlo
                require(self.policy.gamma_argument_max-xhi, 'Gamma argument: '+tag)
                if not math.isfinite(xhi) or xhi > self.policy.gamma_argument_max+1e-10:
                    return dict(passed=False, reason=worst[1], minimum_margin=worst[0] if math.isfinite(worst[0]) else None)
                power = sorted([xlo*math.log(c), xhi*math.log(c)])
                gamma = [math.lgamma(xlo), math.lgamma(xhi)]
                if xlo <= 1.4616321449683623 <= xhi: gamma.append(-.1214862905358496)
                gmin, gmax = min(gamma), max(gamma)
                numerator = [math.log(2)-c+p for p in power]
                kno = [numerator[0]-gmax, numerator[1]-gmin]
                probability = [kno[0]-math.log(mhi), kno[1]-math.log(mlo)]
                for name, (low,high) in [('exp',(-c,-c)),('2exp',(math.log(2)-c,)*2),
                                        ('pow',power),('numerator',numerator),('Gamma',(gmin,gmax)),
                                        ('KNO',kno),('probability',probability)]:
                    require(low-self.log_lo, name+' underflow: '+tag)
                    # Leaves room for adding all histogram bins.
                    require(self.log_hi-high-(math.log(18) if name=='probability' else 0), name+' overflow: '+tag)
        # Native low-multiplicity weights must also be finite and well scaled.
        for k, s in enumerate(('vp','vn')):
            for n, default in [(2,self.p.dis.mult2[k]),(3,self.p.dis.mult3[k])]:
                name=f'DIS-HMultWgt-{s}-EM-m{n}'
                value=(self.centers+self.scales*z)[self.coordinates[name]] if name in self.coordinates else default
                if not math.isfinite(value) or value < 0 or (n==2 and value==0):
                    return dict(passed=False,reason='invalid native join weight '+name,minimum_margin=None)
                if value>0:
                    require(math.log(value)-self.log_lo,'weight underflow '+name)
                    require(self.log_hi-math.log(value)-math.log(18),'weight overflow '+name)
        return dict(passed=worst[0]>=-1e-10, minimum_margin=worst[0], reason=worst[1],
                    Wmax=max(self.policy.hadronization_wmax,cut+self.policy.cache_extension))

    def active(self, z):
        cut, species = self.inputs(z); result=[]
        if 'Wcut' in self.coordinates and self.maximum_wcut-cut<=1e-8:
            normal=np.zeros(len(z));normal[self.coordinates['Wcut']]=-self.scales[self.coordinates['Wcut']]
            result.append(dict(name='GENIE AGKY legacy multiplicity-cap compatibility',value=self.maximum_wcut-cut,
                               normal=normal.tolist(),maximum_wcut=self.maximum_wcut,
                               interpretation='Avoid uninitialized native cap10/cap18 ambiguity; not a physics prior'))
        for p in self.planes(z):
            value=float(p['normal']@z+p['offset'])
            if value > 1e-8: continue
            normal=p['normal'].copy()
            if 'Wcut' in self.coordinates and cut+self.policy.cache_extension > self.policy.hadronization_wmax and p['W']==cut+self.policy.cache_extension:
                i=self.coordinates['Wcut']; normal[i]+=3*species[p['species']][1]/p['W']*self.scales[i]
            result.append(dict(name=p['name'],value=value,normal=normal.tolist(),
                               interpretation='GENIE arithmetic compatibility; not a prior'))
        return result

    def receipt(self):
        return dict(policy=asdict(self.policy),log_lower=self.log_lo,log_upper=self.log_hi,
                    scope='G21 electron p/n continuous W from three-hadron threshold to max(KNO2PYTHIA-Wmax,Wcut+0.1)',
                    gamma_log_at_cap=math.lgamma(self.policy.gamma_argument_max),
                    legacy_cap=dict(first_ambiguous_W=self.legacy_threshold,maximum_wcut=self.maximum_wcut,
                                    reason='Locked AGKYLowW2019 fForceNeuGenLimit is uninitialized; require identical suppressed integral for both cap states'))
