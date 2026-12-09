import argparse
import json
import re
from collections import Counter, defaultdict
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from statistics import mean, median

from benchmark import human_label
from cloud import decode_batch, seconds_until_window
from data import INTENTS, RESULTS, ROOT, corpus, write_json
from experiment import REPEATS, VARIANTS
from prompts import parse_reply

HOSTED = (
    "horde_day",
    "horde_night",
    "horde_qwen_day",
    "horde_llama_json_day",
    "horde_qwen_json_day",
    "horde_llama_json_night",
)


def read(path: Path):
    return json.loads(path.read_text())


def record_labels(items: list[dict], text: str) -> list[dict]:
    digits = re.sub(r"[\s,|]+", "", text)
    if any(row.get("number", i) != i for i, row in enumerate(items, 1)):
        raise ValueError("Benchmark rows must be in the displayed annotation order")
    if re.fullmatch(r"[1-4?]+", digits) is None or len(digits) != len(items):
        raise ValueError(
            f"Expected {len(items)} labels, each 1–4 or ? in displayed order."
        )
    return [
        dict(row, label=None if d == "?" else int(d))
        for row, d in zip(items, digits, strict=True)
    ]


def align_manual_labels(rows: list[dict], full_benchmark: list[dict]) -> list[dict]:
    texts = {r["id"]: r["text"] for r in full_benchmark}
    labels = {}
    for row in rows:
        key = row["id"]
        if key in labels or key not in texts or row["text"] != texts[key]:
            raise ValueError(
                "Personal labels must match distinct, unchanged benchmark utterances"
            )
        if "label" not in row:
            raise ValueError(
                "Personal label is missing. Use null for an explicit abstention."
            )
        labels[key] = row["label"]
    # Retain every timed inference. Only items the annotator labelled affect quality.
    return [{"id": key, "label": labels.get(key)} for key in texts]


def predictions(
    calls: list[dict], gold: dict, cascade: bool = False, hosted: bool = False
) -> dict:
    answers, first_model = {}, {}
    for call in calls:
        ids = call["ids"]
        text = call.get("raw", "")
        parsed = (
            decode_batch(text, len(ids), call.get("protocol", "plain"))
            if hosted
            else parse_reply(text, len(ids))
        )
        if parsed != call["predicted"]:
            raise ValueError("Recorded prediction differs from parsed raw output")
        for key, value in zip(ids, parsed, strict=True):
            if key in answers and not (
                cascade and first_model[key] == "small" and call["model"] == "large"
            ):
                raise ValueError(f"Duplicate prediction for {key}")
            first_model[key] = call["model"]
            answers[key] = value
    if answers.keys() != gold.keys():
        raise ValueError("Predictions and benchmark IDs differ")
    return answers


def quality(gold: dict, answers: dict) -> dict:
    pairs = [(truth, answers[key]) for key, truth in gold.items() if truth is not None]
    correct = sum(truth == pred for truth, pred in pairs)
    f1 = []
    for label in (1, 2, 3, 4):
        tp = sum(truth == pred == label for truth, pred in pairs)
        denominator = sum(truth == label for truth, _ in pairs) + sum(
            pred == label for _, pred in pairs
        )
        f1.append(2 * tp / denominator if denominator else 0)
    return {
        "scored": len(pairs),
        "valid_scored": sum(pred is not None for _, pred in pairs),
        "valid": sum(p is not None for p in answers.values()),
        "correct": correct,
        "accuracy": correct / len(pairs) if pairs else None,
        "macro_f1": mean(f1) if pairs else None,
    }


def resources(calls: list) -> dict:
    measured = [c for c in calls if "input_tokens" in c and "output_tokens" in c]
    return {
        "requests": len(calls),
        "reported_usage": len(measured),
        "input_tokens": sum(c["input_tokens"] for c in measured),
        "output_tokens": sum(c["output_tokens"] for c in measured),
        "wall_s": sum(c["wall_s"] for c in calls),
        "median_request_s": median(c["wall_s"] for c in calls),
    }


def local_summary(report: dict, gold: dict) -> dict:
    groups = defaultdict(dict)
    for run in report["runs"]:
        name, repeat = run["variant"], run["repeat"]
        if repeat in groups[name]:
            raise ValueError(f"Duplicate run {name}/{repeat}")
        calls = run["calls"]
        answers = predictions(calls, gold, cascade=name == "cascade")
        result = quality(gold, answers) | resources(calls)
        result["large_requests"] = sum(c["model"] == "large" for c in calls)
        groups[name][repeat] = result
    if set(groups) != set(VARIANTS) or any(
        set(r) != set(range(REPEATS)) for r in groups.values()
    ):
        raise ValueError("Incomplete set of local experiments")
    summary = {}
    for name in VARIANTS:
        runs = [groups[name][i] for i in range(REPEATS)]
        averages = {
            key: mean(r[key] for r in runs) if runs[0][key] is not None else None
            for key in runs[0]
        }
        summary[name] = {"mean": averages, "per_repeat": runs}
    return summary


def price_per_thousand(inputs: int, outputs: int, prices: dict, size: int) -> float:
    dollars = inputs * Decimal(prices["usd_per_input_token"]) + outputs * Decimal(
        prices["usd_per_output_token"]
    )
    return float(dollars * 1000 / size)


def available_median(values) -> float | None:
    present = [x for x in values if x is not None]
    return median(present) if present else None


def cloud_summary(rows: list, gold: dict, prices: dict) -> dict:
    answers = predictions(rows, gold, hosted=True)
    result = quality(gold, answers) | resources(rows)
    for r in rows:
        stamp = datetime.fromisoformat(r["start_utc"])
        if seconds_until_window(r["window"], stamp):
            raise ValueError("Hosted request started outside its stated time window")
    statuses = [attempt.get("status") for r in rows for attempt in r["attempts"]]
    interrupted = [
        failure for row in rows for failure in row.get("previous_network_failures", [])
    ]
    result.update(
        successful_requests=sum(r["attempts"][-1].get("status") == 200 for r in rows),
        responses_429=statuses.count(429),
        responses_503=statuses.count(503),
        estimated_usage_requests=sum(r.get("estimated_usage") is True for r in rows),
        unknown_usage_precision=sum(r.get("estimated_usage") is None for r in rows),
        prior_network_failures=len(interrupted),
        prior_network_wall_s=sum(f["wall_s"] for f in interrupted),
        workflow_wall_s=result["wall_s"] + sum(f["wall_s"] for f in interrupted),
        median_queue_s=available_median(r.get("queue_s") for r in rows),
        median_global_jobs=available_median(
            r["load"].get("global_requests") for r in rows
        ),
        median_model_queue_tokens=available_median(
            r["load"].get("model_queued_tokens") for r in rows
        ),
        worker_fingerprints=len(
            {r["fingerprint"] for r in rows if r.get("fingerprint")}
        ),
        start_utc=rows[0]["start_utc"],
        last_start_utc=rows[-1]["start_utc"],
    )
    result["projected_usd_per_1000"] = None
    result["load_at_dispatch"] = {}
    for name, empty in (("empty_queue", True), ("busy_queue", False)):
        group = [
            r
            for r in rows
            if r.get("queue_s") is not None
            and r["load"].get("model_queued_tokens") is not None
            and (r["load"]["model_queued_tokens"] == 0) == empty
        ]
        result["load_at_dispatch"][name] = {
            "requests": len(group),
            "median_queue_s": available_median(r["queue_s"] for r in group),
            "median_request_s": available_median(r["wall_s"] for r in group),
        }
    if result["reported_usage"] == len(rows):
        result["projected_usd_per_1000"] = price_per_thousand(
            result["input_tokens"],
            result["output_tokens"],
            prices[rows[0]["model"]],
            len(gold),
        )
    return result


def match_windows(day: list, night: list) -> None:
    def keys(rows):
        return [(r["model"], r["ids"], r["request_sha256"]) for r in rows]

    if (
        any(r["window"] != "day" for r in day)
        or any(r["window"] != "night" for r in night)
        or keys(day) != keys(night)
    ):
        raise ValueError("Day and night payloads must match batch for batch")


def build(
    local_dir: Path,
    hosted_dir: Path,
    benchmark: Path,
    partial: bool,
    source: str = "verified",
) -> dict:
    items = read(benchmark)
    reference_size = len(items)
    if source == "verified":
        for item in items:
            item["label"] = human_label(item)
    elif source == "reading":
        rows = read(ROOT / "reading.json")["rows"]
        labels = {row["id"]: row["label"] for row in rows}
        if len(rows) != len(labels) or labels.keys() != {item["id"] for item in items}:
            raise ValueError("Second reading and benchmark IDs differ")
        for item in items:
            item["label"] = labels[item["id"]]
    elif source == "massive":
        lookup = {str(row["id"]): row for row in corpus() if row["partition"] == "test"}
        for item in items:
            original = lookup[item["id"]]
            if original["utt"] != item["text"]:
                raise ValueError("Corpus reference and benchmark text differ")
            item["label"] = INTENTS.index(original["intent"]) + 1
    elif source == "manual":
        items = align_manual_labels(items, read(ROOT / "benchmark.json"))
    else:
        raise ValueError(f"Unknown source of labels: {source}")
    gold = {}
    for row in items:
        if row["id"] in gold or ("label" not in row and not partial):
            raise ValueError("Benchmark needs unique IDs and reference labels")
        label = row.get("label")
        if label is not None and (type(label) is not int or not 1 <= label <= 4):
            raise ValueError(f"Unexpected benchmark label {label}")
        gold[row["id"]] = label
    if not partial and not any(x is not None for x in gold.values()):
        raise ValueError("At least one reference label is needed")
    scored = sum(x is not None for x in gold.values())
    result = {
        "label_source": source,
        "size": len(gold),
        "reference_size": reference_size,
        "scored_size": scored,
        "outside_reference": len(gold) - reference_size,
        "label_counts": dict(Counter(x for x in gold.values() if x is not None)),
        "uncertain_or_pending": reference_size - scored,
        "local": local_summary(read(local_dir / "local.json"), gold),
        "cloud": {},
    }
    prices = read(hosted_dir / "prices.json")["prices"]
    complete = {}
    for name in HOSTED:
        path = hosted_dir / f"{name}.json"
        if partial and not path.exists():
            continue
        rows = read(path)
        if partial and sum(len(r["ids"]) for r in rows) < len(gold):
            continue
        complete[name] = rows
        result["cloud"][name] = cloud_summary(rows, gold, prices)
    for base in ("horde", "horde_llama_json"):
        day, night = base + "_day", base + "_night"
        if night in complete and day in complete:
            match_windows(complete[day], complete[night])
    result["pending_cloud"] = [name for name in HOSTED if name not in complete]
    return result


def format_tables(result: dict) -> str:
    names = {
        "ru": "0.5B, русский",
        "en": "0.5B, английский",
        "ponytail": "Английский + Ponytail",
        "caveman": "Английский + Caveman",
        "compact": "Короткий промпт",
        "grammar": "Короткий + грамматика",
        "batch4": "Грамматика, по 4 фразы",
        "large_en": "3B, английский",
        "large_grammar": "3B, короткий + грамматика",
        "cascade": "Каскад 0.5B → 3B",
        "gepa": "GEPA",
        "few_shot": "Грамматика + 4 примера",
        "horde_day": "Llama 3.2 3B, текст, день",
        "horde_night": "Llama 3.2 3B, текст, ночь",
        "horde_qwen_day": "Qwen4 35B-A3B, текст, день",
        "horde_llama_json_day": "Llama 3.2 3B, JSON, день",
        "horde_llama_json_night": "Llama 3.2 3B, JSON, ночь",
        "horde_qwen_json_day": "Qwen4 35B-A3B, JSON, день",
    }

    def number(value, places=0, scale=1):
        if value is None:
            return "—"
        return f"{value * scale:,.{places}f}".replace(",", " ").replace(".", ",")

    def base_row(name, r):
        return [
            names[name],
            number(r["correct"], 0 if r["correct"] % 1 == 0 else 2),
            number(r["accuracy"], 1, 100),
            number(r["macro_f1"], 3),
            number(r["valid"]),
            number(r["input_tokens"]),
            number(r["output_tokens"]),
            number(r["wall_s"], 2),
        ]

    columns = [
        "Режим",
        f"Верно из {result['scored_size']}",
        "Accuracy, %",
        "Macro-F1",
        f"В формате из {result['size']}",
        "Токены входа",
        "Токены выхода",
        "Время, с",
    ]
    local = [columns, ["---", *(["---:"] * (len(columns) - 1))]]
    for name, values in result["local"].items():
        local.append(base_row(name, values["mean"]))
    cloud_cols = columns + ["Очередь, с", "USD / 1 000 фраз"]
    hosted = [cloud_cols, ["---", *(["---:"] * (len(cloud_cols) - 1))]]
    for name, r in result["cloud"].items():
        hosted.append(
            base_row(name, r)
            + [number(r["median_queue_s"], 2), number(r["projected_usd_per_1000"], 6)]
        )
    return "\n\n".join(
        "\n".join("| " + " | ".join(row) + " |" for row in table)
        for table in (local, hosted)
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--benchmark",
        type=Path,
        help="Override the reference file for the selected label source.",
    )
    parser.add_argument(
        "--label-source",
        choices=("verified", "reading", "massive", "manual"),
        default="manual",
        help="Use personal labels (default), the human-verified corpus, a separate LLM reading, or the original corpus.",
    )
    parser.add_argument("--local-dir", type=Path, default=RESULTS)
    parser.add_argument("--cloud-dir", type=Path, default=RESULTS)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--markdown",
        action="store_true",
        help="Print the two result tables in Markdown.",
    )
    parser.add_argument(
        "--partial",
        action="store_true",
        help="Allow missing reference labels or incomplete hosted runs.",
    )
    parser.add_argument(
        "--record", help="Record an annotator's own labels in display order (1–4 or ?)."
    )
    args = parser.parse_args()
    if args.benchmark is None:
        filename = (
            "personal_benchmark.json"
            if args.label_source == "manual"
            else "benchmark.json"
        )
        args.benchmark = ROOT / filename
    if args.record is not None:
        items = read(args.benchmark)
        annotated = record_labels(items, args.record)
        if any("intent_scores" in row for row in items) and args.output is None:
            parser.error(
                "Use --output for custom labels to keep the human-verified reference intact."
            )
        if (
            any("label" in row for row in items)
            and args.output is None
            and annotated != items
        ):
            parser.error(
                "This benchmark is already labelled. Choose a new file with --output."
            )
        write_json(args.output or args.benchmark, annotated)
        return
    summary = build(
        args.local_dir, args.cloud_dir, args.benchmark, args.partial, args.label_source
    )
    if args.markdown:
        tables = format_tables(summary)
        if args.output:
            args.output.write_text(tables + "\n")
        else:
            print(tables)
    elif args.output:
        write_json(args.output, summary)
    else:
        print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
