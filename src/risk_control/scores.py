"""
Score normalization and set size selection for adaptive hypothesis selection.

Implements phi_gamma transformation, softmax with temperature, repeat decay for
repeated hypotheses, and n* = min{j : sum s_i >= lambda} (clipped to [1, 5]).

Note: In ~20% of cases the risk/loss is not monotonic in lambda (Section 5.2 of
the paper); CRC does not provide formal guarantees in those settings (Appendix E).
"""

from typing import Union
import numpy as np


def phi_gamma(scores: np.ndarray, gamma: float, eps: float = 1e-10) -> np.ndarray:
    """
    Phi_gamma transformation. Matches main_for_ltt normalize_scores:
    f_id = scores, f_inv = -1.0 / scores; return (1-gamma)*f_inv + gamma*f_id.
    """
    scores = np.asarray(scores, dtype=float)
    safe = np.where(np.abs(scores) < eps, np.sign(scores) * eps, scores)
    f_inv = -1.0 / safe
    f_id = scores
    return (1.0 - gamma) * f_inv + gamma * f_id


def softmax_tau(x: np.ndarray, tau: float) -> np.ndarray:
    """
    Softmax with temperature tau. Output sums to 1.0.
    Matches main_for_ltt softmax: e_x = exp((x - max(x)) / temp), then normalize.
    """
    x = np.asarray(x, dtype=float)
    x = (x - np.max(x)) / tau  # numerical stability, same as reference
    e = np.exp(x)
    return e / e.sum()


def _apply_repeat_decay(scores: np.ndarray, beta: float, max_size: int) -> np.ndarray:
    """
    Match main_for_ltt compute_new_score: extend to max_size by repeatedly
    appending (scores * beta) until len >= max_size, then truncate.
    Optionally apply same-as-previous penalty (reference has this commented).
    """
    scores = np.asarray(scores, dtype=float).ravel()
    if len(scores) == 0:
        return np.zeros(max_size)
    # REPEAT_FOR_MAX_SET_SIZE (main_for_ltt compute_new_score): on each repetition, multiply the added part with repeat_penalty.
    # When repeat_penalty is False/0, reference uses scores*0 → extend with zeros (exact match).
    if beta is False or beta is None:
        repeat_penalty = 0.0
    else:
        repeat_penalty = float(beta)
    while len(scores) < max_size:
        scores = np.hstack((scores, scores * repeat_penalty))
    scores = scores[:max_size]
    # Same-as-previous penalty: reference has this block commented in compute_new_score, so we omit for exact match.
    return scores


class AdaptiveScoreNormalizer:
    """
    Normalize raw ASR log-likelihood scores for set size selection.

    Steps:
    1. Optionally apply repeat decay (beta) to repeated entries and extend to max_size.
    2. phi_gamma transformation.
    3. Softmax with temperature tau.
    Output: probabilities (s_1,...,s_5) summing to 1.0.

    Note: ~20% non-monotonicity in risk w.r.t. lambda is documented in Section 5.2.
    """

    def __init__(
        self,
        gamma: float = 0.5,
        tau: float = 0.05,
        beta: float = 1.25,
        max_set_size: int = 5,
    ):
        self.gamma = gamma
        self.tau = tau
        self.beta = beta
        self.max_set_size = max_set_size

    def __call__(
        self,
        scores: Union[np.ndarray, list],
        eps: float = 1e-10,
    ) -> np.ndarray:
        """
        Normalize scores to a probability vector of length max_set_size.

        Args:
            scores: Raw log-likelihoods (length 1 to 5, or more; first max_set_size used).
            eps: Small constant for phi_gamma.

        Returns:
            Array of length max_set_size summing to 1.0.
        """
        scores = _apply_repeat_decay(
            np.asarray(scores, dtype=float),
            self.beta,
            self.max_set_size,
        )
        transformed = phi_gamma(scores, self.gamma, eps=eps)
        return softmax_tau(transformed, self.tau)


def select_set_size(
    normalized_scores: np.ndarray,
    lambda_threshold: float,
    max_set_size: int = 5,
) -> int:
    """
    Select set size n* = min{j : sum_{i=1}^j s_i >= lambda}, clipped to [1, max_set_size].

    Args:
        normalized_scores: Probability vector (s_1,...,s_k), sum = 1.
        lambda_threshold: Cumulative threshold in (0, 1].
        max_set_size: Upper bound on returned set size.

    Returns:
        Set size in [1, max_set_size].
    """
    normalized_scores = np.asarray(normalized_scores, dtype=float).ravel()
    cumsum = np.cumsum(normalized_scores[:max_set_size])
    # First index (0-based) where cumsum >= lambda; then n* = index + 1
    hits = np.where(cumsum >= lambda_threshold)[0]
    if len(hits) == 0:
        return max_set_size
    n_star = int(hits[0]) + 1
    return max(1, min(n_star, max_set_size))
