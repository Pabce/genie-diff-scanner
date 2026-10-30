"""The live sparse fold must retain explicit and moving-node derivatives."""
import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from diff_xsec.observables import c12,inelastic_c12 as f,prepared_c12 as dense
from diff_xsec.observables.sparse_c12 import dis_node,SparseFold
from diff_xsec.models import dis_join,res_em
from diff_xsec.inference.fit_spec import FitSpec
from diff_xsec.parameters.g21 import CONTROLS
from test_res_dis import grid


def test_spec_selects_every_supported_xml_control():
    spec=FitSpec.from_dict(json.loads((Path(__file__).parents[1]/'config/xml-fit-all-supported.json').read_text()))
    assert {c.name for c in spec.free}=={c.name for c in CONTROLS}
    assert len(spec.free)==36 and all(c.prior_sigma is None for c in spec.free)


def test_dis_only_kernel_preserves_full_parameter_jacobian():
    spec=FitSpec.from_dict(json.loads((Path(__file__).parents[1]/'config/xml-fit-all-supported.json').read_text()))
    bound=spec.bind(c12.replace(c12.Parameters(),'PDF-Q2min',.80001));g=grid();rule=f.rules(2,4,4,64)
    point=jnp.array([1.5,.9,.8]);pn=.18;w=1.25
    def compare(z):
        p=bound.unpack(z).inelastic;join=dis_join.build(p.dis,p.common,True)
        value=dis_node(g,p,point,pn,w,True,rule,join)
        _,wo,bare,_=dense.node(g,p,*point,pn,w,True,rule,res_em.normalizations(p.res,p.common,rule.normalization))
        reference=bare*p.dis.scale*jnp.where(wo<p.common.wcut,p.dis.nrb_scale*dis_join.evaluate(join,wo),1.)
        return jnp.stack([value,reference])
    z=jnp.linspace(-.03,.03,36).at[20].set(.1)
    values=jax.jit(compare)(z);jac=jax.jit(jax.jacrev(compare))(z)
    np.testing.assert_allclose(values[0],values[1],rtol=2e-13)
    np.testing.assert_allclose(jac[0],jac[1],rtol=2e-11,atol=2e-10)


def test_sparse_fold_physical_zero_before_quadrature():
    spec=FitSpec.from_dict({'free':['Wcut']});bound=spec.bind()
    model=c12.Model(None,None,grid())
    sparse=SparseFold(model,bound,f.rules(2,2,2,16),component='res')
    value,jac,counts=sparse.evaluate(np.zeros(1),[2.222,2.1,.999])
    np.testing.assert_array_equal(value,0.);np.testing.assert_array_equal(jac,0.)
    assert counts==[]
