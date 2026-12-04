from pathlib import Path
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.core import load_model_manifest
from genie_diff_scanner.core.elastic import compile_free_elastic

MANIFEST = Path(__file__).parents[1]/'config/free-elastic-bba07.json'


def test_integrated_free_adapter_matches_independent_generic_native_oracle():
    spec = load_model_manifest(MANIFEST)
    model = compile_free_elastic(spec)
    points = jnp.array([[1., .05], [1., .2], [1., .8]])
    values = model.evaluate(dict(spec['parameters']), points).total
    # Independent GEVGDriver/Hybrid path, not the direct FF validation helper.
    native = np.array([79983.09925458723, 2693.8158047623856, 30.920454885602947])
    np.testing.assert_allclose(values, native, rtol=3e-14)


def test_operator_products_and_unknown_dependencies():
    spec = load_model_manifest(MANIFEST)
    model = compile_free_elastic(spec, free_parameters=('BBA07-Gep-a1', 'QEL-EM-XSecScale'))
    points = jnp.array([[1., .05], [1., .2]])
    p = dict(spec['parameters'])
    jac = model.jacobian(p, points)
    direction, cotangent = jnp.array([.3, -.1]), jnp.array([.6, .2])
    value, jvp = model.jvp(p, points, direction)
    _, vjp = model.vjp(p, points, cotangent)
    np.testing.assert_allclose(jvp, jac@direction, rtol=2e-14)
    np.testing.assert_allclose(vjp, cotangent@jac, rtol=2e-14)
    np.testing.assert_allclose(jac[:, 1], value, rtol=2e-14)
    with pytest.raises(ValueError, match='supported continuous'):
        compile_free_elastic(spec, free_parameters=('unsupported-table-knob',))
    with pytest.raises(NotImplementedError):
        compile_free_elastic(spec, probe_pdg=14)
    with pytest.raises(ValueError, match='exactly'):
        model.evaluate(dict(p, ignored_control=1.), points)
    with pytest.raises(ValueError, match='undefined at zero'):
        compile_free_elastic(spec, target_pdg=2112).evaluate(dict(p, **{'AnomMagnMoment-P': 0.}), points)


def test_cut_zeros_are_physical_and_malformed_points_fail():
    spec = load_model_manifest(MANIFEST)
    model = compile_free_elastic(spec)
    p = dict(spec['parameters'])
    result = model.evaluate(p, [[1., 0.], [1., .01]])
    assert np.all(np.asarray(result.total) == 0)
    assert np.isnan(model.evaluate(p, [[-1., .2]]).total).all()
    with pytest.raises(ValueError, match='invalid prediction'):
        model.jacobian(p, [[-1., .2]])
    with pytest.raises(ValueError, match='invalid prediction'):
        model.jvp(p, [[1., float('nan')]], jnp.ones(len(model.free_parameters)))


def test_qualified_factory_rejects_implicit_float32():
    import subprocess
    import sys
    code = ("import jax; jax.config.update('jax_enable_x64', False); "
            "from genie_diff_scanner.core import load_model_manifest; "
            "from genie_diff_scanner.core.elastic import compile_free_elastic; "
            f"compile_free_elastic(load_model_manifest({str(MANIFEST)!r}))")
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
    assert result.returncode != 0 and 'requires JAX x64' in result.stderr
