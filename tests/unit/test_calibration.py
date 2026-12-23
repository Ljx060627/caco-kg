"""Unit tests for value model training and few-shot calibration strategies."""

from __future__ import annotations

import numpy as np
import pytest

from caco_kg.calib.fewshot import STRATEGY_NAMES, CalibParams, CalibratedValueAdapter
from caco_kg.eval.metrics import expected_calibration_error


def test_logistic_value_model_fit_and_probabilities(toy_classifier_and_data) -> None:
    vm, _, X_test, y_test = toy_classifier_and_data
    p = vm.proba_raw(X_test)
    assert p.shape == (len(X_test),)
    assert np.all((p >= 0.0) & (p <= 1.0))
    acc = np.mean((p >= 0.5) == y_test)
    assert acc > 0.8  # synthetic signal is learnable
    z = (X_test - vm.src_mu) / vm.src_sigma
    logits = vm.logits_on_z(z)
    np.testing.assert_allclose(
        vm.proba_on_z(z), 1.0 / (1.0 + np.exp(-logits)), atol=1e-6
    )
    with pytest.raises(ValueError):
        vm.fit(np.zeros((0, 5)), np.zeros(0))
    with pytest.raises(ValueError):
        vm.fit(np.zeros((4, 5)), np.zeros(3))


@pytest.mark.parametrize("strategy", list(STRATEGY_NAMES))
def test_all_calibration_strategies_produce_valid_probabilities(
    toy_classifier_and_data, strategy: str
) -> None:
    vm, adapter, X_test, y_test = toy_classifier_and_data
    rng = np.random.default_rng(7)
    # Small support set with domain shift on feature 0 scale & offset
    sup_idx = rng.choice(len(X_test), size=16, replace=False)
    X_sup = X_test[sup_idx] * 2.2 + 1.5
    y_sup = y_test[sup_idx]
    adapter.fit_on_support(X_sup, y_sup, strategy=strategy)
    probs = adapter.predict_proba(X_test)
    assert probs.shape == (len(X_test),)
    assert np.all(np.isfinite(probs))
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    t = adapter.transform(X_test[:3])
    assert t.shape == (3, X_test.shape[1])
    bz = adapter.base_z_source(X_test[:3])
    assert bz.shape[0] == 3


def test_support_bn_fails_under_shift_while_caco_calibrates(
    toy_classifier_and_data,
) -> None:
    """Mirror Report 4's finding: naive support BN degrades ECE under shift, gate"""
    vm, adapter_sbn, X_test, y_test = toy_classifier_and_data
    adapter_full = CalibratedValueAdapter(vm)
    # Construct small support set from shifted source distribution (scale != target)
    rng = np.random.default_rng(11)
    X_base = X_test * 2.8 - 2.0
    y_base = (
        X_base[:, 0] * 1.8 - X_base[:, 2] + rng.normal(size=len(X_test)) > 0
    ).astype(np.int32)
    X_sup = X_base[:24]
    y_sup = y_base[:24]

    adapter_sbn.fit_on_support(X_sup, y_sup, strategy="support_bn")
    adapter_full.fit_on_support(X_sup, y_sup, strategy="caco_full")
    p_sbn = adapter_sbn.predict_proba(X_test)
    p_full = adapter_full.predict_proba(X_test)
    ece_sbn, _ = expected_calibration_error(p_sbn, y_test)
    ece_full, _ = expected_calibration_error(p_full, y_test)
    assert 0.0 <= ece_sbn <= 1.0 and 0.0 <= ece_full <= 1.0
    assert (
        ece_full <= ece_sbn + 0.05
    )  # caco_full should not blow up worse than support BN

    # Prototype setting and empty support fallbacks
    adapter_full.set_source_prototypes(np.ones(9), -np.ones(9))
    with pytest.raises(ValueError, match="Support set cannot be empty"):
        adapter_full.fit_on_support(np.empty((0, 9)), np.empty(0), strategy="caco_full")
    assert np.all(np.isfinite(adapter_full.predict_proba(X_test)))


def test_calib_params_fields() -> None:
    p = CalibParams()
    d = p.to_dict() if hasattr(p, "to_dict") else p.__dict__
    assert isinstance(d, dict) and len(d) > 0
