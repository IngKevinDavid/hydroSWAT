"""Tests for hydrological metrics module."""

import numpy as np
import pytest
from hydroswat.metrics import (
    nse, kge, pbias, rsr, r_squared, rmse, mae, trmse,
    fdc_signature, pbias_fdc_midsegment,
    pbias_fdc_target_segment, gof_metrics,
)


class TestNSE:
    def test_perfect_fit(self):
        obs = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        assert nse(obs, obs) == pytest.approx(1.0)

    def test_mean_prediction(self):
        obs = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        sim = np.full_like(obs, np.mean(obs))
        assert nse(obs, sim) == pytest.approx(0.0, abs=1e-10)

    def test_worse_than_mean(self):
        obs = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        sim = np.array([5.0, 4.0, 3.0, 2.0, 1.0])
        assert nse(obs, sim) < 0.0


class TestKGE:
    def test_perfect_fit(self):
        obs = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        result = kge(obs, obs)
        assert result['kge'] == pytest.approx(1.0)
        assert result['r'] == pytest.approx(1.0)
        assert result['alpha'] == pytest.approx(1.0)
        assert result['beta'] == pytest.approx(1.0)


class TestPBIAS:
    def test_perfect_fit(self):
        obs = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        assert pbias(obs, obs) == pytest.approx(0.0)

    def test_overestimation(self):
        obs = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        sim = obs * 1.1
        assert pbias(obs, sim) == pytest.approx(10.0)

    def test_underestimation(self):
        obs = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        sim = obs * 0.9
        assert pbias(obs, sim) == pytest.approx(-10.0)


class TestR2:
    def test_perfect_correlation(self):
        obs = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        sim = obs * 2 + 1
        assert r_squared(obs, sim) == pytest.approx(1.0)


class TestTRMSE:
    def test_perfect_fit(self):
        obs = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        assert trmse(obs, obs) == pytest.approx(0.0, abs=1e-10)

    def test_lambda_parameter(self):
        obs = np.array([0.1, 0.5, 1.0, 2.0, 5.0])
        sim = obs * 1.1
        assert trmse(obs, sim, lam=0.3) >= 0
        assert trmse(obs, sim, lam=0.0) >= 0


class TestFDCSignature:
    def test_returns_dict(self):
        obs = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
        sim = np.array([1.1, 2.2, 2.8, 4.1, 4.9, 6.1, 7.0, 8.2, 8.8, 10.1])
        sig = fdc_signature(sim, obs)
        assert 'Speak' in sig
        assert 'Shigh' in sig
        assert 'Smid' in sig
        assert 'Slow' in sig
        assert 'FDCsign' in sig


class TestGOFMetrics:
    def test_returns_default_metrics(self):
        obs = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
        sim = np.array([1.1, 2.2, 2.8, 4.1, 4.9, 6.1, 7.0, 8.2, 8.8, 10.1])
        result = gof_metrics(obs, sim)
        assert isinstance(result, float)
        assert -1 <= result <= 1

    def test_all_metrics(self):
        obs = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
        sim = np.array([1.1, 2.2, 2.8, 4.1, 4.9, 6.1, 7.0, 8.2, 8.8, 10.1])
        metrics = gof_metrics(obs, sim, all_metrics=True)
        assert 'nse' in metrics
        assert 'kge' in metrics
        assert 'pbias' in metrics
        assert 'rsr' in metrics
        assert 'r_squared' in metrics
        assert 'rmse' in metrics
        assert 'mae' in metrics
        assert 'trmse' in metrics
        assert 'fdc_signature' in metrics

    def test_minimize_mode(self):
        obs = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
        sim = np.array([1.1, 2.2, 2.8, 4.1, 4.9, 6.1, 7.0, 8.2, 8.8, 10.1])
        metrics = gof_metrics(obs, sim, all_metrics=True, minimize=True)
        assert metrics['nse'] >= 0
        assert metrics['pbias'] >= 0


class TestNSGA2:
    def test_basic_optimization(self):
        from hydroswat.nsga2 import nsga2R

        def schaffer_fn(params, fn_args):
            x = params[0]
            f1 = x ** 2
            f2 = (x - 2) ** 2
            return [f1, f2]

        result = nsga2R(
            fn=schaffer_fn,
            varNo=1,
            objDim=2,
            lowerBounds=[-5.0],
            upperBounds=[5.0],
            popSize=50,
            generations=20,
            cprob=0.7,
            XoverDistIdx=5,
            mprob=0.2,
            MuDistIdx=10,
        )

        assert 'parameters' in result
        assert 'objectives' in result
        assert 'paretoFrontRank' in result
        assert 'crowdingDistance' in result
        assert len(result['parameters']) > 0
        assert len(result['objectives']) > 0

    def test_best_compromise(self):
        from hydroswat.calibration import best_compromise_solution

        F = np.array([[0.15, 5.2], [0.08, 12.3], [0.25, 2.1], [0.12, 8.7]])
        X = np.array([[0.1, 500, 0.8], [0.15, 800, 0.75], [0.05, 1200, 0.85], [0.12, 600, 0.78]])
        best = best_compromise_solution({'objectives': F, 'parameters': X})

        assert 'objectives' in best
        assert 'index' in best
        assert 'parameters' in best
        assert best['index'] >= 0
        assert best['index'] < len(F)
