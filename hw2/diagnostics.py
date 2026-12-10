import numpy as np

from aggregation import DawidSkene, labels_from_probabilities, majority_vote


def worker_profiles(
    model: DawidSkene,
    calibration_votes: np.ndarray,
    test_votes: np.ndarray,
    test_gold: np.ndarray,
) -> dict:
    """Compare fitted P(vote | class) to held-out counts in the same order."""
    counts = np.zeros(model.confusion.shape, dtype=int)
    tasks, workers = np.nonzero(test_votes != -1)
    np.add.at(counts, (workers, test_gold[tasks], test_votes[tasks, workers]), 1)
    support = (calibration_votes != -1).sum(axis=0)
    # Keys are one-based column numbers in the source CSV.
    return {
        str(worker + 1): {
            "calibration_votes": int(n),
            "model_confusion": model.confusion[worker].tolist(),
            "test_confusion_counts": counts[worker].tolist(),
        }
        for worker, n in enumerate(support)
    }


def _explain_case(
    model: DawidSkene, row: np.ndarray, row_number: int, expert: int
) -> dict:
    workers = np.flatnonzero(row != -1)
    # Row zero keeps every vote. Each remaining row omits one actual voter.
    variants = np.tile(row, (len(workers) + 1, 1))
    variants[np.arange(1, len(variants)), workers] = -1
    probabilities = model.predict_proba(variants)
    decisions = labels_from_probabilities(probabilities)
    return {
        "rte_csv_row": row_number,
        "vote_counts": np.bincount(row[workers], minlength=2).tolist(),
        "majority_vote": int(majority_vote(row[None, :])[0]),
        "dawid_skene": int(decisions[0]),
        "expert": expert,
        "p_yes": float(probabilities[0, 1]),
        "votes": [
            {
                "worker_column": int(worker) + 1,
                "vote": int(row[worker]),
                "p_yes_without_vote": float(probabilities[i, 1]),
                "label_without_vote": int(decisions[i]),
                "changes_decision": bool(decisions[i] != decisions[0]),
            }
            for i, worker in enumerate(workers, start=1)
        ],
    }


def disagreement_group(
    model: DawidSkene, votes: np.ndarray, gold: np.ndarray, rows: np.ndarray
) -> dict:
    """Describe the given source rows where the two binary methods disagree."""
    cases = [
        _explain_case(model, votes[row], int(row) + 1, int(gold[row]))
        for row in rows
    ]
    gains = sum(case["dawid_skene"] == case["expert"] for case in cases)
    return {
        "count": len(cases),
        "gains": gains,
        "losses": len(cases) - gains,
        "participating_workers": int((votes[rows] != -1).any(axis=0).sum()),
        "cases_changed_by_one_removal": sum(
            any(vote["changes_decision"] for vote in case["votes"])
            for case in cases
        ),
        "cases": cases,
    }
