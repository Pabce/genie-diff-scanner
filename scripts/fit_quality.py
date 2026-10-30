"""Local-linear fit diagnostics for joint fits with diagonal Gaussian errors.

For a whitened residual Jacobian J, H = J J^+ is the local projection onto
identifiable parameter directions. Panel g receives effective dof
N_g - tr(H_gg), so panel dof sum to N - rank(J). These are approximate
nonlinear-fit diagnostics, not p-values or a convergence assessment.
"""
import numpy as np


def report(data,prediction,weighted_jacobian,*,rank_rtol=1e-10):
    y=np.asarray(data['xsec_nb_sr_GeV']);sigma=np.asarray(data['error_random_nb_sr_GeV'])
    group=np.asarray(data['E_GeV']);prediction=np.asarray(prediction)
    jac=np.asarray(weighted_jacobian)
    if (prediction.shape!=y.shape or jac.ndim!=2 or jac.shape[0]!=len(y) or len(y)==0 or
        not all(np.isfinite(x).all() for x in (y,sigma,group,prediction,jac)) or np.any(sigma<=0) or not 0<rank_rtol<1):
        raise ValueError('Expected finite point predictions, positive errors and an N-by-P whitened Jacobian')
    u,s,_=np.linalg.svd(jac,full_matrices=False)
    rank=int(np.count_nonzero(s>rank_rtol*s[0])) if len(s) and s[0]>0 else 0
    leverage=np.sum(u[:,:rank]**2,axis=1)
    chi=(prediction-y)**2/sigma**2
    def block(mask):
        n=int(np.count_nonzero(mask));allocated=float(leverage[mask].sum());nu=n-allocated
        value=float(chi[mask].sum())
        return {'points':n,'allocated_parameters':allocated,'effective_dof':nu,'chi2':value,
                'chi2_per_effective_dof':value/nu if nu>1e-10 else None,'chi2_per_point':value/n}
    return {'method':'local-linear joint-fit leverage; diagonal random errors; no priors or active constraints',
            'interpretation':'approximate dof diagnostic at saved parameters; no convergence or p-value claim',
            'rank_rtol':rank_rtol,'parameter_columns':jac.shape[1],'identifiable_rank':rank,
            'singular_values':s.tolist(),'global':block(np.ones(len(y),dtype=bool)),
            'spectra':{str(float(e)):block(group==e) for e in np.unique(group)}}
