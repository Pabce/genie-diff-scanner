"""Unit-response wrapper profiling physical QE/MEC/RES normalization scales.

The underlying Evaluator owns caches and numerical/physics qualification. Its
cache receives unit-scale parameters only; recombined predictions are identified
separately and never written under that unit-response key. ``evaluate`` and other
underlying methods remain unprofiled, for diagnostics at an explicit full vector.
"""
import hashlib
import numpy as np
from . import variable_projection
from genie_diff_scanner.parameters import g21


SCALE_NAMES=('QEL-EM-XSecScale','MEC-EM-XSecScale','RES-EM-XSecScale')


def _key(z):return hashlib.sha256(np.asarray(z,dtype='<f8').tobytes()).hexdigest()


class ProfiledEvaluator:
    def __init__(self,evaluator):
        self.evaluator=evaluator
        names=tuple(evaluator.bound.names)
        identifiers=tuple(g21.resolve(name).canonical if g21.resolve(name).canonical in names else name for name in SCALE_NAMES)
        if not all(name in names for name in identifiers):
            raise ValueError('Profiling requires all QE/MEC/RES normalization controls')
        self.scale_indices=np.array([names.index(name) for name in identifiers],dtype=int)
        self.outer_indices=np.array([i for i in range(len(names)) if i not in self.scale_indices],dtype=int)
        for i in self.scale_indices:
            c=evaluator.bound.spec.free[i]
            if c.lower not in (None,0.) or c.upper is not None or c.prior_mean is not None or c.prior_sigma is not None:
                raise ValueError('Profiled scales require nonnegative-only bounds and no priors')
        self.centers=np.asarray(evaluator.bound.centers,dtype=float)
        self.coordinate_scales=np.asarray([c.scale for c in evaluator.bound.spec.free],dtype=float)
        error=np.asarray(evaluator.data['error_random_nb_sr_GeV'],dtype=float)
        target=np.asarray(evaluator.data['xsec_nb_sr_GeV'],dtype=float)
        if error.ndim!=1 or target.shape!=error.shape or not np.isfinite(error).all() or np.any(error<=0) or not np.isfinite(target).all():
            raise ValueError('Finite observations and positive errors required for profiling')
        self.error=error;self.target=target/error
        self.last_solution=None;self.last_z=None;self.last_outer_jacobian=None;self.last_unit_z=None;self.receipt=None

    def __getattr__(self,name):return getattr(self.evaluator,name)

    @property
    def fit_level(self):return self.evaluator.fit_level

    @fit_level.setter
    def fit_level(self,value):self.evaluator.fit_level=value

    def objective(self,z,gradient=True):
        """Return unprofiled full-coordinate derivatives at the fitted full vector.

        ``last_outer_jacobian`` is the exact *whitened profiled residual* Jacobian
        for outer GN. ``jac`` in the return tuple remains the full component
        Jacobian in scaled fit coordinates for full-model fallback and dof checks.
        Thus no fitted amplitude is removed from final physical diagnostics.
        """
        self.last_solution=None;self.last_z=None;self.last_outer_jacobian=None;self.receipt=None
        z=np.asarray(z,dtype=float)
        if z.shape!=self.centers.shape or not np.isfinite(z).all():raise ValueError('Invalid full fit coordinate vector')
        unit=z.copy();ids=self.scale_indices;outer=self.outer_indices
        unit[ids]=(1-self.centers[ids])/self.coordinate_scales[ids]
        values,jac=self.evaluator.evaluate(unit,self.fit_level,gradient=gradient)
        values=np.asarray(values,dtype=float)
        if values.shape!=(len(self.error),4) or not np.isfinite(values).all():raise ValueError('Invalid four-component unit response')
        basis=values[:,:3]/self.error[:,None];offset=values[:,3]/self.error
        derivative_args={};linearity=None
        if gradient:
            jac=np.asarray(jac,dtype=float)
            if jac.shape!=values.shape+(len(z),) or not np.isfinite(jac).all():raise ValueError('Invalid full component Jacobian')
            expected=np.zeros((len(values),4,3))
            for channel,i in enumerate(ids):expected[:,channel,channel]=values[:,channel]*self.coordinate_scales[i]
            delta=abs(jac[:,:,ids]-expected)/self.error[:,None,None]
            tolerance=2e-11*np.maximum(1.,abs(expected)/self.error[:,None,None])
            if not np.all(delta<=tolerance):raise ValueError('Unit-response scale linearity contract failed')
            linearity=dict(passed=True,max_error_units=float(np.max(delta)),relative_tolerance=2e-11)
            if len(outer):
                derivative_args=dict(basis_jacobian=jac[:,:3,outer]/self.error[:,None,None],
                                     offset_jacobian=jac[:,3,outer]/self.error[:,None])
        solution=variable_projection.solve(basis,self.target,offset,**derivative_args)
        fitted=z.copy();fitted[ids]=(solution.scales-self.centers[ids])/self.coordinate_scales[ids]
        raw_scale_coordinates=fitted[ids].copy()
        # Preserve the existing scaled_bounds convention: even a mathematical
        # zero uses the first representable coordinate inside its lower bound.
        # This is a one-ULP representation adjustment, not a weakened guard.
        lower=np.nextafter(-self.centers[ids]/self.coordinate_scales[ids],np.inf)
        fitted[ids]=np.maximum(fitted[ids],lower)
        represented=self.centers[ids]+self.coordinate_scales[ids]*fitted[ids]
        combined=values.copy();combined[:,:3]*=represented[None,:]
        full_jac=full_gradient=None
        if gradient:
            full_jac=jac.copy();full_jac[:,:3,:]*=represented[None,:,None]
            full_jac[:,:,ids]=0.
            for channel,i in enumerate(ids):full_jac[:,channel,i]=values[:,channel]*self.coordinate_scales[i]
        residual=(combined.sum(axis=1)-self.target*self.error)/self.error
        if not np.allclose(residual,solution.residual,rtol=2e-12,atol=2e-12):
            raise ArithmeticError('Profiled component recombination changed the residual')
        if gradient:full_gradient=2*np.mean(residual[:,None]*full_jac.sum(axis=1)/self.error[:,None],axis=0)
        self.last_solution=solution;self.last_z=fitted.copy();self.last_unit_z=unit.copy()
        self.last_outer_jacobian=solution.profile_jacobian
        if gradient and not len(outer) and solution.differentiable:self.last_outer_jacobian=np.zeros((len(values),0))
        self.receipt=dict(input_key=_key(z),unit_response_key=_key(unit),profiled_key=_key(fitted),
                          input_z=z.tolist(),unit_z=unit.tolist(),profiled_z=fitted.tolist(),level=self.fit_level,
                          scale_names=list(SCALE_NAMES),physical_scales=solution.scales.tolist(),
                          represented_physical_scales=represented.tolist(),
                          scale_coordinate_nudges=(fitted[ids]-raw_scale_coordinates).tolist(),
                          outer_indices=outer.tolist(),active=solution.active.tolist(),rank=solution.rank,
                          differentiable=solution.differentiable,status=solution.status,gradient=bool(gradient),
                          scale_linearity=linearity,full_parameter_count=len(z),outer_parameter_count=len(outer))
        return float(np.mean(residual*residual)),full_gradient,combined,full_jac
