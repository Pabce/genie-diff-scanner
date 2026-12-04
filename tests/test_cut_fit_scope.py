"""Specialized benchmark must not silently freeze a newly selected XML knob."""
import importlib
from pathlib import Path

import pytest

from genie_diff_scanner.inference.fit_spec import Coordinate, FitSpec


def test_cut_benchmark_rejects_unprepared_dependencies_and_unhandled_priors(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    benchmark = importlib.import_module('check_cut_fit')
    with pytest.raises(ValueError, match='freeze selected dependencies'):
        benchmark.functions(None, FitSpec((Coordinate('BY-A'),)))
    with pytest.raises(ValueError, match='no priors'):
        benchmark.functions(None, FitSpec((Coordinate('Wcut', prior_mean=1.7, prior_sigma=.1),)))
