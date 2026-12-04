import jax
import jax.numpy as jnp
import numpy as np
import pytest

from genie_diff_scanner.core.compiled import Numerics
from genie_diff_scanner.core.contracts import Current, Interaction, Measure, Parameter, Prediction, Status, Target
from genie_diff_scanner.core.nuclear_elastic_folding import _ScalarBinPrediction
from genie_diff_scanner.core.prediction_adapter import compile_prediction


jax.config.update('jax_enable_x64', True)


def test_single_column_vjp_refines_rows_before_cotangent_contraction():
    interaction = Interaction(14,Current.NC,Target(1000060120,12,6),'QEL',2112)
    spec = {'schema_version':1,'algorithm':'genie::AhrensNCELPXSec','configuration':'Default',
            'reference_profile':'Checked outgoing-bin transpose fixture','parameters':{'scale':0.}}

    def response(displacement):
        def point(parameters,row):
            value = jnp.atleast_1d(1.+parameters['scale']*(2.+displacement*row[0]))
            status = jnp.full((1,),Status.OK)
            return Prediction(value,status,status,jnp.zeros(1))
        return point

    def adapter(displacement):
        model = compile_prediction(spec, interaction=interaction,observable='lepton_energy_bin',
            coordinates=('probe_energy',),measure=Measure((),'GeV^-2','per_nucleon','integral'),
            fine=response(0.),coarse=response(displacement),numerics=Numerics(relative_tolerance=1e-6),
            registry=(Parameter('genie::AhrensNCELPXSec','resolved XML','scale',activity='active'),))
        return _ScalarBinPrediction(**vars(model))

    parameters = {'scale':0.}
    points = [[-1.],[1.]]
    value,pullback = adapter(0.).vjp(parameters,points,[.2,.6])
    np.testing.assert_array_equal(value,[1.,1.])
    np.testing.assert_allclose(pullback,[1.6],rtol=2e-15)

    # The two opposite errors cancel for this cotangent but each row has
    # an unqualified derivative because its independent refinement fails.
    with pytest.raises(ValueError,match='Derivative quadrature refinement'):
        adapter(.01).vjp(parameters,points,[1.,1.])
