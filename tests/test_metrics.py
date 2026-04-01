"""Tests for hydrological metrics module."""

import numpy as np
import pytest
from hydroswat.metrics import (
    nse, kge, pbias, rsr, r_squared, rmse, mae, trmse,
    flow_duration_curve, fdc_signature, pbias_fdc_midsegment,
    pbias_fdc_target_segment, gof_metrics,
)


class TestNSE:
    def test_perfect_fit(self):
        obs = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        assert nse(obs, obs) == pytest.approx(1.0)

    def test_mean_prediction(self):
        obs = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        mean_val = np.mean(obs)
        sim = np.full_like(obs, mean_val)
        assert nse(sim, obs) == pytest.approx(0.0, abs=1e-10)

    def test_worse_than_mean(self):
        obs = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        sim = np.array([5.0, 4.0, 3.0, 2.0, 1.0])
        assert nse(sim, obs) < 0.0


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
        assert pbias(sim, obs) == pytest.approx(10.0)

    def test_underestimation(self):
        obs = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        sim = obs * 0.9
        assert pbias(sim, obs) == pytest.approx(-10.0)


class TestR2:
    def test_perfect_correlation(self):
        obs = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        sim = obs * 2 + 1
        assert r_squared(sim, obs) == pytest.approx(1.0)


class TestTRMSE:
    def test_perfect_fit(self):
        obs = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        assert trmse(obs, obs) == pytest.approx(0.0, abs=1e-10)

    def test_lambda_parameter(self):
        obs = np.array([0.1, 0.5, 1.0, 2.0, 5.0])
        sim = obs * 1.1
        result_lam3 = trmse(sim, obs, lam=0.3)
        result_lam0 = trmse(sim, obs, lam=0.0)
        assert result_lam3 >= 0
        assert result_lam0 >= 0

    def test_positive_values_only(self):
        obs = np.array([0.1, 0.5, 1.0, 2.0, 5.0])
        sim = obs * 1.1
        assert trmse(sim, obs) >= 0


class TestFlowDurationCurve:
    def test_basic(self):
        flows = np.array([10.0, 5.0, 20.0, 2.0, 15.0])
        exc, fdc = flow_duration_curve(flows)
        assert len(exc) == 5
        assert len(fdc) == 5
        assert fdc[0] > fdc[-1]

    def test_sorted_descending(self):
        flows = np.array([1.0, 5.0, 3.0, 2.0, 4.0])
        _, fdc = flow_duration_curve(flows)
        for i in range(len(fdc) - 1):
            assert fdc[i] >= fdc[i + 1]


class TestFDCSignature:
    def test_returns_dict(self):
        obs = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
        sim = np.array([1.1, 2.2, 2.8, 4.1, 4.9, 6.1, 7.0, 8.2, 8.8, 10.1])
        sig = fdc_signature(sim, obs)
        assert 'pbias_high' in sig
        assert 'pbias_mid' in sig
        assert 'pbias_low' in sig
        assert 'pbias_total' in sig


class TestGOFMetrics:
    def test_returns_default_metrics(self):
        obs = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
        sim = np.array([1.1, 2.2, 2.8, 4.1, 4.9, 6.1, 7.0, 8.2, 8.8, 10.1])
        metrics = gof_metrics(obs, sim)

        assert 'nse' in metrics
        assert 'pbias' in metrics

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

    def test_specific_metric(self):
        obs = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        sim = np.array([1.1, 2.0, 3.0, 4.0, 5.0])
        result = gof_metrics(obs, sim, metric='nse')
        assert isinstance(result, float)

    def test_minimize_mode(self):
        obs = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
        sim = np.array([1.1, 2.2, 2.8, 4.1, 4.9, 6.1, 7.0, 8.2, 8.8, 10.1])
        metrics = gof_metrics(obs, sim, all_metrics=True, minimize=True)

        assert metrics['nse'] >= 0
        assert metrics['pbias'] >= 0

    def test_digits_rounding(self):
        obs = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
        sim = np.array([1.1, 2.2, 2.8, 4.1, 4.9, 6.1, 7.0, 8.2, 8.8, 10.1])
        metrics = gof_metrics(obs, sim, all_metrics=True, digits=2)

        for val in metrics.values():
            if isinstance(val, float):
                decimal_str = str(val).split('.')[-1] if '.' in str(val) else ''
                assert len(decimal_str) <= 2
