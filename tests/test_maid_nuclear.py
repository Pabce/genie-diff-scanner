import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.models import maid_nuclear as n,maid_fallback as f
from genie_diff_scanner.core.contracts import Target,Status
from test_maid_fallback import P,H,R,C,COUNTS,RES,ARGS


def test_nuclear_fallback_count_once_and_shared_xml_partials():
    target=Target(1000180400,40,18)
    for hit,count in ((2212,18),(2112,22)):
        args=ARGS|{'hit':hit}
        fn=lambda scale:n.fallback_density(P|{'RES-EM-XSecScale':scale},RES,H,R,5.,1.9,.2,target=target,**args).value
        result=n.fallback_density(P,RES,H,R,5.,1.9,.2,target=target,**args)
        child=f.density(P,RES,H,R,5.,1.9,.2,**args)
        assert result.value_status==Status.OK and result.value>0
        np.testing.assert_array_equal(result.value,count*child.value)
        assert jax.grad(fn)(P['RES-EM-XSecScale'])==0
        bad=n.fallback_density(P|{'PionMass':jnp.nan},RES,H,R,5.,1.9,.2,target=target,**args)
        assert bad.value_status==Status.INVALID_INPUT and jnp.isnan(bad.value)


def test_stationary_target_schema_rejects_free_and_mismatched_target():
    with pytest.raises(ValueError):n.fallback_density(P,RES,H,R,5.,1.9,.2,target=Target(1000010010,1,1),**ARGS)
