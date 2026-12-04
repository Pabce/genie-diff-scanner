"""Conservative dependency planning for reviewed XML fit selections.

Select exact RES/spline preparation only when its fixed-input proof holds.
Other selections run the general moving-boundary fold inside autodiff.
"""
from dataclasses import dataclass
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import threading
import time
import jax
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import nuclear_parameters,tensor_em
from genie_diff_scanner.observables import c12,inelastic_c12,prepared_c12,cut_density_c12

FAST_XML=set(c12.INITIAL_FIT)|{
    f'{prefix}-{species}' for prefix in ('KNO-Alpha','KNO-Beta','KNO-LevyC') for species in ('vp','vn')
}|{f'DIS-HMultWgt-{species}-EM-m{n}' for species in ('vp','vn') for n in (2,3)}|{'RFG-NucRemovalE@Pdg=1000060120'}


def strategy(bound,points,join_mode='scanner_cached'):
    free={c.name for c in bound.controls}
    dependencies=sorted({d for c in bound.controls for d in c.dependencies})
    candidate=free<=FAST_XML and join_mode=='scanner_cached'
    cut_candidate=candidate
    ceiling=None
    if candidate:
        ceiling=max(float(prepared_c12.support_ceiling(bound.fixed.inelastic,*p)) for p in points)
        candidate=float(bound.fixed.inelastic.common.wcut)>ceiling
        for coordinate,control in zip(bound.spec.free,bound.controls):
            if control.name=='Wcut' and (coordinate.lower is None or coordinate.lower<=ceiling or
                                         coordinate.upper is None or coordinate.upper>=2.9):
                candidate=False  # Honor a requested search domain crossing the join.
    tensor_live='mec_coordinates' in dependencies
    cached=['tensor_unit_values'] if not tensor_live else []
    if candidate:cached+=['nuclear_quadrature','res_basis','unjoined_dis_weighted_nodes']
    elif cut_candidate:cached+=['native_W_and_Wo_Gaussian_measures','res_basis']
    route='exact_res_and_spline' if candidate else 'gaussian_cut_measure' if cut_candidate else 'general_moving_boundary'
    domain='certified support < Wcut < 2.9 GeV; outside-domain evaluations rejected' if candidate else 'native cached-join domain; moving Wcut integrated explicitly' if cut_candidate else 'general moving boundaries'
    return dict(strategy=route,
                free_xml=sorted(free),live_dependencies=dependencies,cached=cached,
                live_tensor_coordinates=tensor_live,support_ceiling_GeV=ceiling,
                domain=domain,
                note='No millisecond timing claim for general selections. Caching is limited to the listed quantities.')


def cache_key(bound,model,points,rules,join_mode):
    """Identity includes fixed inputs, asset contents, quadrature and selection."""
    free=set(bound.names)
    fixed={'.'.join(map(str,path)):float(value) for path,value in nuclear_parameters._paths(bound.fixed)
           if '.'.join(map(str,path)) not in free}
    hasher=hashlib.sha256(json.dumps(dict(version=1,fixed=fixed,free=sorted(free),join_mode=join_mode,
                                       jax=jax.__version__,x64=jax.config.x64_enabled),sort_keys=True).encode())
    # A prepared cache is invalid after any implementation change, even if the
    # parameter vector is identical. Array payloads lock the actual loaded assets.
    for source in sorted(Path(__file__).resolve().parents[1].rglob('*.py')):
        hasher.update(source.relative_to(Path(__file__).resolve().parents[1]).as_posix().encode())
        hasher.update(source.read_bytes())
    for value in jax.tree.leaves((model,points,rules)):
        array=np.asarray(value)
        hasher.update(str((array.shape,array.dtype.str)).encode());hasher.update(array.tobytes())
    return hasher.hexdigest()


@contextmanager
def _progress(label,callback):
    stop=threading.Event();start=time.monotonic()
    def loop():
        while not stop.wait(15):
            if callback:callback(f'{label}: computing ({time.monotonic()-start:.0f}s elapsed)')
    worker=threading.Thread(target=loop,daemon=True);worker.start()
    try:yield
    finally:stop.set();worker.join()


def _digest(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def _announce(message):
    print(message,flush=True)


def _point_checkpoint(path,compute):
    receipt=path.with_suffix('.json')
    if path.exists() and receipt.exists():
        if _digest(path)!=json.loads(receipt.read_text())['sha256']:raise ValueError('Corrupt preparation checkpoint')
        with np.load(path) as d:
            return dict(tensor=d['tensor'],res=d['res'],q2=float(d['q2']),ceiling=float(d['ceiling']),
                        species=[(d['wo0'],d['weight0']),(d['wo1'],d['weight1'])])
    if path.exists():path.rename(path.with_suffix(f'.unreceipted-{time.time_ns()}'))
    value=compute();temp=path.with_suffix('.tmp')
    with temp.open('wb') as stream:
        np.savez(stream,**{k:value[k] for k in ('tensor','res','q2','ceiling')},
                 wo0=value['species'][0][0],weight0=value['species'][0][1],wo1=value['species'][1][0],weight1=value['species'][1][1])
    temp.replace(path)
    temp=receipt.with_suffix('.tmp');temp.write_text(json.dumps(dict(sha256=_digest(path))));temp.replace(receipt)
    return value


@dataclass
class PreparedFit:
    bound: object
    model: object
    points: object
    rules: tuple
    plans: tuple
    tensors: object
    report: dict
    join_mode: str

    def components(self,z,level=1):
        p=self.bound.unpack(z)
        if self.report['strategy']=='exact_res_and_spline':
            result=prepared_c12._values_from_parameters(self.plans[level],p)
        elif self.report['strategy']=='gaussian_cut_measure':
            inelastic=cut_density_c12.values(self.plans[level],p)
            good=jax.vmap(lambda point:inelastic_c12.valid(p.inelastic,*point))(self.points)
            result=jnp.concatenate([jnp.zeros((len(self.points),2)),jnp.where(good[:,None],inelastic,jnp.nan)],axis=1)
        else:
            inelastic=jax.vmap(lambda point:inelastic_c12.integral(self.model.pdf,p.inelastic,*point,self.rules[level],self.join_mode))(self.points)
            result=jnp.concatenate([jnp.zeros((len(self.points),2)),inelastic],axis=1)
            good=jax.vmap(lambda point:inelastic_c12.valid(p.inelastic,*point)&inelastic_c12.join_valid(p.inelastic,self.join_mode))(self.points)
            result=jnp.where(good[:,None],result,jnp.nan)
        if self.report['live_tensor_coordinates']:
            values,status=jax.vmap(lambda point:c12._tensors(self.model,p,*point))(self.points)
            # QE coordinates are fixed here; reject MEC knot derivatives.
            good=(status[:,0]<=tensor_em.NONSMOOTH)&(status[:,1]==tensor_em.OK)
            values=jnp.where(good[:,None],values,jnp.nan)
        else:
            values=self.tensors*jnp.asarray([p.qe_scale,p.mec_scale])
        result=result.at[:,:2].set(values)
        return jnp.where(self.bound.valid(z),result,jnp.nan)

    def checked(self,z,*,rtol=2e-4,atol=1e-6):
        """Accept components only after values AND scaled gradients refine."""
        a,b=self.components(z,0),self.components(z,1)
        ga=jax.jacrev(lambda x:self.components(x,0))(z)
        gb=jax.jacrev(lambda x:self.components(x,1))(z)
        ve,ge=jnp.abs(a-b),jnp.abs(ga-gb)
        good=jnp.isfinite(b)&(ve<=atol+rtol*jnp.abs(b))&jnp.all(jnp.isfinite(gb)&(ge<=atol+rtol*jnp.abs(gb)),axis=-1)
        p=self.bound.unpack(z)
        collision=jax.vmap(lambda point:inelastic_c12.nonsmooth(p.inelastic,*point,self.join_mode,
            include_pdf_floor='inelastic.dis.pdf_q2_min' in self.bound.names))(self.points)
        good=good.at[:,2:].set(good[:,2:]&~collision[:,None])
        return dict(components=jnp.where(good,b,jnp.nan),jacobian=jnp.where(good[:,:,None],gb,jnp.nan),
                    accepted=good,value_error=ve,gradient_error=ge)

    def loss(self,z,data,errors,*,level=1):
        """Point-data diagonal chi2 in nb/(sr GeV), plus explicit priors only.

        Use checked at validation checkpoints; this hot path alone does not
        establish quadrature convergence. Covariance handling is separate.
        """
        if jnp.shape(data)!=(len(self.points),) or jnp.shape(errors)!=(len(self.points),):
            raise ValueError('Data and errors must have shape (N,)')
        prediction=self.components(z,level).sum(axis=1)/(2*jnp.pi)
        valid=jnp.all(jnp.isfinite(data))&jnp.all(jnp.isfinite(errors)&(errors>0))
        value=jnp.sum(((prediction-data)/errors)**2)+self.bound.prior_chi2(z)
        return jnp.where(valid,value,jnp.nan)


def prepare(bound,model,points,rule,refined_rule,*,join_mode='scanner_cached',checkpoint_dir=None,progress=_announce,cut_settings=None):
    if not jax.config.x64_enabled:raise ValueError('Enable JAX x64 before preparing a physics fit')
    points=np.asarray(points,dtype=float)
    if points.ndim!=2 or points.shape[1]!=3 or not len(points) or not np.isfinite(points).all():
        raise ValueError('Expected finite nonempty (N,3) E,Eprime,cosine points')
    if join_mode not in ('scanner_cached','direct'):raise ValueError('Unsupported join mode')
    report=strategy(bound,points,join_mode)
    rules=(rule,refined_rule);plans=[]
    report['cache_key']=cache_key(bound,model,points,rules,join_mode)
    if report['strategy']=='gaussian_cut_measure':
        if checkpoint_dir is None:raise ValueError('Provide checkpoint_dir for resumable Gaussian preparation')
        settings=cut_settings or [dict(momentum=4,order=6,width=.01,phi=8),dict(momentum=8,order=10,width=.005,phi=12)]
        if len(settings)!=2:raise ValueError('Provide two independent Gaussian refinement settings')
        report['cut_settings']=settings
        report['cache_key']=hashlib.sha256((report['cache_key']+json.dumps(settings,sort_keys=True)).encode()).hexdigest()
        folder=Path(checkpoint_dir);folder.mkdir(parents=True,exist_ok=True);identity=folder/'identity.json'
        if identity.exists():
            if json.loads(identity.read_text())['cache_key']!=report['cache_key']:raise ValueError('Preparation identity mismatch')
        else:
            if any(folder.iterdir()):raise ValueError('Unidentified nonempty checkpoint directory')
            identity.write_text(json.dumps(dict(cache_key=report['cache_key'])))
        for level,setting in enumerate(settings):
            values=[]
            for i,point in enumerate(points):
                path=folder/f'level-{level}-point-{i:04d}.npz';receipt=path.with_suffix('.json')
                if path.exists() and receipt.exists():
                    if _digest(path)!=json.loads(receipt.read_text())['sha256']:raise ValueError('Corrupt Gaussian checkpoint')
                else:
                    if path.exists():path.rename(path.with_suffix(f'.unreceipted-{time.time_ns()}'))
                    if progress:progress(f'Prepare Gaussian level {level+1}/2 point {i+1}/{len(points)}')
                    with _progress(f'Gaussian level {level+1} point {i+1}',progress):
                        value=cut_density_c12.prepare_point(model,bound.fixed,point,**setting)
                    cut_density_c12.save_point(path,value)
                    temp=receipt.with_suffix('.tmp');temp.write_text(json.dumps(dict(sha256=_digest(path))));temp.replace(receipt)
                values.append(cut_density_c12.load_point(path))
            plans.append(cut_density_c12.assemble(values))
    if report['strategy']=='exact_res_and_spline':
        if checkpoint_dir is None:raise ValueError('Provide checkpoint_dir for resumable exact preparation')
        folder=Path(checkpoint_dir);folder.mkdir(parents=True,exist_ok=True)
        identity=folder/'identity.json'
        if identity.exists():
            if json.loads(identity.read_text())['cache_key']!=report['cache_key']:raise ValueError('Preparation identity mismatch')
        else:
            if any(folder.iterdir()):raise ValueError('Unidentified nonempty checkpoint directory')
            identity.write_text(json.dumps(dict(cache_key=report['cache_key'])))
        for level,r in enumerate(rules):
            values=[]
            for i,point in enumerate(points):
                if progress:progress(f'Prepare level {level+1}/2 point {i+1}/{len(points)}')
                with _progress(f'Level {level+1} point {i+1}',progress):
                    values.append(_point_checkpoint(folder/f'level-{level}-point-{i:04d}.npz',
                        lambda:prepared_c12.prepare_point(model,bound.fixed,point,r)))
            plans.append(prepared_c12.assemble(values,bound.fixed))
    unit=bound.fixed._replace(qe_scale=1.,mec_scale=1.)
    values,status=jax.vmap(lambda point:c12._tensors(model,unit,*point))(jnp.asarray(points))
    if np.any(~np.isin(np.asarray(status),[tensor_em.OK,tensor_em.NONSMOOTH])):
        raise ValueError('Invalid tensor component at preparation')
    return PreparedFit(bound,model,jnp.asarray(points),rules,tuple(plans),values,report,join_mode)
