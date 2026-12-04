"""Source bridge: only the exact Woods-Saxon arithmetic is replaced."""
import inspect
from genie_diff_scanner.models import photon_coherent as original,photon_coherent_stable as stable


def test_prediction_body_is_identical_to_accepted_provider():
    assert inspect.getsource(stable.prediction)==inspect.getsource(original.prediction)
    assert stable.chart is original.chart
    assert stable.discriminant is original.discriminant
    assert stable.Constants is original.Constants
