"""Rebuild the test benchmark from the public intent and human checks in MASSIVE."""

import argparse
from pathlib import Path

from data import INTENTS, ROOT, corpus, splits, write_json


def human_label(item: dict) -> int | None:
    votes = item["intent_scores"]
    if any(type(vote) is not int or vote not in (0, 1, 2) for vote in votes):
        raise ValueError("Unknown MASSIVE intent score")
    yes = votes.count(1)
    if yes >= 2 and 2 * yes > len(votes):
        return INTENTS.index(item["intent"]) + 1
    return None


def add_judgments(items: list[dict], source: list[dict]) -> list[dict]:
    lookup = {str(row["id"]): row for row in source if row["partition"] == "test"}
    result = []
    for number, item in enumerate(items, 1):
        row = lookup[item["id"]]
        if row["utt"] != item["text"] or row["intent"] not in INTENTS:
            raise ValueError(f"Unexpected corpus entry for {item['id']}")
        votes = {}
        for judgment in row["judgments"]:
            worker, score = str(judgment["worker_id"]), judgment["intent_score"]
            if worker in votes and votes[worker] != score:
                raise ValueError("A worker's judgments conflict")
            votes[worker] = score
        localizer = str(row["worker_id"])
        omitted = localizer in votes
        votes.pop(localizer, None)
        result.append(
            {
                "number": number,
                "id": item["id"],
                "text": item["text"],
                "intent": row["intent"],
                "intent_scores": [votes[worker] for worker in sorted(votes)],
                "localizer_vote_omitted": omitted,
            }
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "benchmark.json")
    args = parser.parse_args()
    write_json(args.output, add_judgments(splits()["test"], corpus()))
