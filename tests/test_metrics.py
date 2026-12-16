import numpy as np

from metrics import ensure_probabilities, classification_metrics


def test_probability_output_is_not_softmaxed_twice():
    probs = np.array([[0.1, 0.9], [0.8, 0.2]], dtype=float)
    observed = ensure_probabilities(probs)
    assert np.allclose(observed, probs)
    metrics = classification_metrics(np.array([1, 0]), probs)
    assert metrics["accuracy"] == 1.0


def test_logits_are_converted_to_probabilities():
    logits = np.array([[0.0, 2.0], [3.0, 1.0]])
    probs = ensure_probabilities(logits)
    assert np.allclose(probs.sum(axis=1), 1.0)
    assert np.array_equal(probs.argmax(axis=1), np.array([1, 0]))
