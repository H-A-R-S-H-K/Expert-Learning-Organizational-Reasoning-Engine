"""Confidence calibration.

The old system reported 0.95 confidence while missing key facts. Here confidence is
GROUNDED in evidence (coverage + faithfulness) and drops to a floor when the system abstains.
ECE lets us show grounded confidence is better calibrated than the model's self-reported number.
"""
import numpy as np
from src.embeddings import embed, cosine

ABSTAIN_MARKERS = ["could not find", "couldn't find", "not available", "no record",
                   "no evidence", "cannot be answered", "not in the"]
ABSTAIN_CONFIDENCE = 0.2


def is_abstention(answer: str) -> bool:
    a = answer.lower()
    return any(m in a for m in ABSTAIN_MARKERS)


def grounded_confidence(faithfulness: float, retrieval_coverage, answer: str = "") -> float:
    """Ground confidence in evidence. Abstention -> low floor. No gold set -> use faithfulness."""
    if answer and is_abstention(answer):
        return ABSTAIN_CONFIDENCE
    if retrieval_coverage is None:
        return round(float(faithfulness), 3)
    return round(0.5 * float(faithfulness) + 0.5 * float(retrieval_coverage), 3)


def self_consistency(answers: list[str]) -> float:
    """Mean pairwise semantic agreement across resampled answers (higher = more confident)."""
    if len(answers) < 2:
        return 1.0
    vecs = [embed([a])[0] for a in answers]
    sims = [cosine(vecs[i], vecs[j]) for i in range(len(vecs)) for j in range(i + 1, len(vecs))]
    return round(float(np.mean(sims)), 3)


def compute_ece(confidences: list[float], accuracies: list[float], n_bins: int = 5) -> float:
    """Expected Calibration Error: weighted gap between confidence and accuracy across bins."""
    confidences = np.asarray(confidences, dtype=float)
    accuracies = np.asarray(accuracies, dtype=float)
    if len(confidences) == 0:
        return 0.0
    bins = np.linspace(0, 1, n_bins + 1)
    n = len(confidences)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (confidences >= lo) & (confidences < hi) if i < n_bins - 1 else (confidences >= lo) & (confidences <= hi)
        if mask.sum() > 0:
            ece += mask.sum() / n * abs(accuracies[mask].mean() - confidences[mask].mean())
    return round(float(ece), 3)
