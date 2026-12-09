import argparse
import hashlib
import json
import random
import time
from contextlib import ExitStack
from datetime import UTC, datetime
from pathlib import Path

import gepa
from data import ASSETS, DATA, ROOT, digest, splits, write_json
from gepa.adapters.default_adapter.default_adapter import EvaluationResult
from inference import Client, local_model
from prompts import BATCH, COMPACT, EN, RU, grammar, numbered, parse_reply, wrap

REPEATS = 3
VARIANTS = (
    "ru",
    "en",
    "ponytail",
    "caveman",
    "compact",
    "grammar",
    "batch4",
    "large_en",
    "large_grammar",
    "cascade",
    "gepa",
    "few_shot",
)
REFLECTION = """You are editing the rulebook used by a different classifier.
Below is its old rulebook, followed by examples from the training set and the expected labels.
Old rulebook:
<curr_param>
Training feedback:
<side_info>
Write a NEW compact English rulebook. Include an explicit decision rule for one
confusion in the feedback. Include a short Russian example and its expected digit
for each of the four classes. Keep the numeric meanings and require a single digit
on the first line. Return the new rulebook between triple backticks."""


def measure(
    client: Client, items: list[dict], instruction: str, constrained: bool = False
) -> dict:
    size = len(items)
    user = items[0]["text"] if size == 1 else numbered(items)
    messages = [
        {"role": "system", "content": instruction},
        {"role": "user", "content": user},
    ]
    item = client.chat(
        messages,
        rules=grammar(size) if constrained else None,
        confidence=constrained and size == 1,
    )
    item["ids"] = [i["id"] for i in items]
    item["predicted"] = parse_reply(item["raw"], size)
    return item


def counters(calls: list[dict]) -> dict:
    return {
        key: sum(c[key] for c in calls)
        for key in ("input_tokens", "output_tokens", "wall_s")
    } | {"requests": len(calls)}


def calibrate(small: Client, large: Client, dev: list[dict]) -> dict:
    start = time.perf_counter()
    small_calls = [measure(small, [row], COMPACT, True) for row in dev]
    large_calls = [measure(large, [row], COMPACT, True) for row in dev]
    options = []
    thresholds = sorted({0.0, *(c["digit_probability"] for c in small_calls)})
    for threshold in thresholds:
        routed = correct = 0
        for row, first, second in zip(dev, small_calls, large_calls, strict=True):
            escalate = first["digit_probability"] < threshold
            routed += int(escalate)
            correct += int(
                (second if escalate else first)["predicted"][0] == row["label"]
            )
        if routed <= 0.4 * len(dev):
            options.append(
                {"threshold": threshold, "correct": correct, "routed": routed}
            )
    best = max(options, key=lambda o: (o["correct"], -o["routed"], -o["threshold"]))
    return {
        "choice": best,
        "options": options,
        "wall_s": time.perf_counter() - start,
        "calls": counters(small_calls + large_calls),
    }


def tune(small: Client, large: Client, samples: dict) -> dict:
    calls = {"task": [], "reflection": []}

    def task_lm(messages):
        item = small.chat(messages)
        calls["task"].append(item)
        return item["raw"]

    def reflection_lm(prompt):
        messages = (
            [{"role": "user", "content": prompt}] if isinstance(prompt, str) else prompt
        )
        item = large.chat(
            messages, limit=512, temperature=0.7, seed=1042 + len(calls["reflection"])
        )
        calls["reflection"].append(item)
        return item["raw"]

    def evaluator(example, response):
        predicted = parse_reply(response)[0]
        gold = int(example["answer"])
        feedback = f"Expected label {gold}. Parsed label: {predicted}. The first line must be just the digit."
        return EvaluationResult(float(gold == predicted), feedback)

    def adapt(rows):
        return [
            {"input": r["text"], "answer": str(r["label"]), "additional_context": {}}
            for r in rows
        ]

    start = time.perf_counter()
    result = gepa.optimize(
        seed_candidate={"instruction": EN},
        trainset=adapt(samples["train"]),
        valset=adapt(samples["dev"]),
        task_lm=task_lm,
        evaluator=evaluator,
        reflection_lm=reflection_lm,
        reflection_prompt_template=REFLECTION,
        reflection_minibatch_size=4,
        max_metric_calls=160,
        skip_perfect_score=False,
        seed=42,
        acceptance_criterion="improvement_or_equal",
        display_progress_bar=False,
    )
    return {
        "instruction": result.best_candidate["instruction"],
        "best_index": result.best_idx,
        "candidates": result.candidates,
        "dev_scores": result.val_aggregate_scores,
        "metric_calls": result.total_metric_calls,
        "wall_s": time.perf_counter() - start,
        "usage": {key: counters(values) for key, values in calls.items()},
    }


def make_instructions(tuning: dict, train: list[dict]) -> dict[str, str]:
    examples = [
        next(row for row in train if row["label"] == label) for label in (1, 2, 3, 4)
    ]
    few_shot = (
        COMPACT
        + "\nExamples:\n"
        + "\n".join(f"{r['text']} -> {r['label']}" for r in examples)
    )
    return {
        "ru": RU,
        "en": EN,
        "ponytail": wrap("ponytail"),
        "caveman": wrap("caveman"),
        "compact": COMPACT,
        "grammar": COMPACT,
        "batch4": BATCH,
        "large_en": EN,
        "large_grammar": COMPACT,
        "cascade": COMPACT,
        "gepa": tuning["gepa"]["instruction"],
        "few_shot": few_shot,
    }


def run_variant(
    name: str,
    items: list[dict],
    clients: dict[str, Client],
    instructions: dict,
    threshold: float,
) -> list[dict]:
    size = 4 if name == "batch4" else 1
    constrained = name in {"grammar", "large_grammar", "batch4", "cascade", "few_shot"}
    client = clients["large" if name.startswith("large_") else "small"]
    calls = []
    for begin in range(0, len(items), size):
        batch = items[begin : begin + size]
        first = measure(client, batch, instructions[name], constrained)
        calls.append(first)
        if name == "cascade" and first["digit_probability"] < threshold:
            calls.append(measure(clients["large"], batch, COMPACT, True))
    return calls


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--server", type=Path, default=DATA / "llama-b8329" / "llama-server"
    )
    parser.add_argument("--run", type=Path, default=ROOT / "runs" / "reproduce")
    parser.add_argument(
        "--tuning",
        type=Path,
        help="Reuse an explicitly supplied fitted prompt and threshold.",
    )
    args = parser.parse_args()
    samples = splits()
    versions = {
        f: digest(ROOT / f)
        for f in ("experiment.py", "inference.py", "data.py", "prompts.py")
    }
    setup = {
        "train": samples["train"],
        "dev": samples["dev"],
        "assets": ASSETS,
        "implementation": versions,
    }
    fit_id = hashlib.sha256(json.dumps(setup, sort_keys=True).encode()).hexdigest()
    log_dir = ROOT / "runs" / "logs"
    with ExitStack() as stack:
        clients = {
            n: stack.enter_context(local_model(args.server, n, log_dir))
            for n in ("small", "large")
        }
        tuning_path = args.run / "tuning.json"
        if args.tuning:
            tuning = json.loads(args.tuning.read_text())
        elif tuning_path.is_file():
            tuning = json.loads(tuning_path.read_text())
        else:
            tuning = {
                "fit_id": fit_id,
                "gepa": tune(clients["small"], clients["large"], samples),
                "cascade": calibrate(
                    clients["small"], clients["large"], samples["dev"]
                ),
            }
        if tuning.get("fit_id") != fit_id:
            raise ValueError(
                "Training inputs or implementation changed. Use a new run directory."
            )
        write_json(tuning_path, tuning)
        instructions = make_instructions(tuning, samples["train"])
        signature = [samples["test"], tuning, instructions, VARIANTS]
        fingerprint = hashlib.sha256(
            json.dumps(signature, sort_keys=True).encode()
        ).hexdigest()
        run_path = args.run / "local.json"
        report = (
            json.loads(run_path.read_text())
            if run_path.exists()
            else {"fingerprint": fingerprint, "runs": []}
        )
        if report["fingerprint"] != fingerprint:
            raise ValueError("Use a new run directory for different inputs or tuning.")
        done = {(r["repeat"], r["variant"]) for r in report["runs"]}
        for repeat in range(REPEATS):
            items = list(samples["test"])
            random.Random(310 + repeat).shuffle(items)
            order = list(VARIANTS)
            random.Random(710 + repeat).shuffle(order)
            for name in order:
                if (repeat, name) in done:
                    continue
                timestamp = datetime.now(UTC).isoformat()
                calls = run_variant(
                    name,
                    items,
                    clients,
                    instructions,
                    tuning["cascade"]["choice"]["threshold"],
                )
                report["runs"].append(
                    {
                        "repeat": repeat,
                        "variant": name,
                        "start_utc": timestamp,
                        "calls": calls,
                    }
                )
                write_json(run_path, report)
                print(f"Pass {repeat + 1}: {name}, {len(calls)} calls", flush=True)


if __name__ == "__main__":
    main()
