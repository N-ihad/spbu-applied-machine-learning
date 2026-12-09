import hashlib
import json
import unittest
from collections import Counter
from contextlib import redirect_stdout
from datetime import datetime
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from benchmark import add_judgments, human_label
from cloud import decode_batch, make_payload, run, seconds_until_window
from data import INTENTS, ROOT, splits, write_json
from prompts import parse_reply
from report import (
    align_manual_labels,
    match_windows,
    predictions,
    price_per_thousand,
    quality,
    record_labels,
    resources,
)
from report import main as report_main


class ProtocolTests(unittest.TestCase):
    def test_default_report_uses_personal_labels_and_times_the_full_batch(self):
        with (
            patch("sys.argv", ["report.py", "--partial"]),
            redirect_stdout(StringIO()) as output,
        ):
            report_main()
        summary = json.loads(output.getvalue())
        personal = json.loads((ROOT / "personal_benchmark.json").read_text())
        full = json.loads((ROOT / "benchmark.json").read_text())
        self.assertEqual(summary["label_source"], "manual")
        self.assertEqual(summary["reference_size"], len(personal))
        self.assertEqual(
            summary["scored_size"], sum(row["label"] is not None for row in personal)
        )
        self.assertEqual(summary["size"], len(full))
        self.assertEqual(summary["outside_reference"], len(full) - len(personal))
        self.assertEqual(summary["local"]["en"]["mean"]["requests"], len(full))

    def test_manual_subset_counts_only_personal_labels(self):
        full = [
            {"id": "a", "text": "first", "intent": "alarm_set"},
            {"id": "b", "text": "second", "intent": "alarm_query"},
            {"id": "c", "text": "third", "intent": "calendar_query"},
        ]
        marks = record_labels([full[2], full[0]], "3?")
        aligned = {r["id"]: r["label"] for r in align_manual_labels(marks, full)}
        self.assertEqual(aligned, {"a": None, "b": None, "c": 3})
        self.assertEqual(quality(aligned, {"a": 1, "b": 2, "c": 3})["scored"], 1)
        for invalid in (
            [marks[0], marks[0]],
            [dict(marks[0], text="changed")],
            [full[1]],
        ):
            with self.assertRaises(ValueError):
                align_manual_labels(invalid, full)

    def test_verified_gold_requires_independent_majority_and_two_explicit_yes_votes(
        self,
    ):
        utterance = {"id": "x", "text": "пример"}
        original = {
            "id": "x",
            "utt": "пример",
            "intent": "alarm_set",
            "partition": "test",
            "worker_id": "translator",
            "judgments": [
                {"worker_id": "translator", "intent_score": 1},
                {"worker_id": "first", "intent_score": 1},
                {"worker_id": "first", "intent_score": 1},
                {"worker_id": "second", "intent_score": 2},
            ],
        }
        item = add_judgments([utterance], [original])[0]
        self.assertTrue(item["localizer_vote_omitted"])
        self.assertEqual(item["intent_scores"], [1, 2])
        self.assertIsNone(human_label(item))
        self.assertIsNone(human_label(dict(item, intent_scores=[1, 1, 0, 2])))
        self.assertEqual(human_label(dict(item, intent_scores=[1, 1, 2])), 1)
        self.assertEqual(human_label(dict(item, intent_scores=[1, 1])), 1)
        with self.assertRaises(ValueError):
            human_label(dict(item, intent_scores=[1, 5]))
        with self.assertRaises(ValueError):
            add_judgments([dict(utterance, text="другая фраза")], [original])

    def test_blind_stratified_disjoint_samples(self):
        rows = []
        for partition in ("train", "dev", "test"):
            for intent in INTENTS:
                for i in range(12):
                    key = f"{partition}-{intent}-{i}"
                    rows.append(
                        {
                            "id": key,
                            "intent": intent,
                            "partition": partition,
                            "utt": key if i % 3 else f"Duplicate {intent} {i}",
                        }
                    )
        with patch("data.corpus", return_value=rows):
            samples = splits()
        with patch("data.corpus", return_value=list(reversed(rows))):
            self.assertEqual(samples, splits())
        self.assertEqual(len(samples["test"]), 24)
        self.assertTrue(all(set(r) == {"id", "text"} for r in samples["test"]))
        for part, count in (("train", 6), ("dev", 5)):
            self.assertEqual(
                Counter(r["label"] for r in samples[part]),
                dict.fromkeys(range(1, 5), count),
            )
        texts = [r["text"].lower() for part in samples.values() for r in part]
        self.assertEqual(len(texts), len(set(texts)))

    def test_human_answers_keep_ambiguity_and_order(self):
        items = [{"id": "z", "text": "first"}, {"id": "a", "text": "second"}]
        self.assertEqual([r["label"] for r in record_labels(items, "2, ?")], [2, None])
        for bad in ("", "1", "123", "24!", "15"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                record_labels(items, bad)

    def test_parsers_do_not_shift_a_malformed_batch(self):
        self.assertEqual(parse_reply("3\nExplanation"), [3])
        self.assertEqual(parse_reply("I choose 3."), [None])
        self.assertEqual(parse_reply("1, 4, 2, 2", 4), [1, 4, 2, 2])
        self.assertEqual(parse_reply("1,4,2", 4), [None] * 4)
        self.assertEqual(decode_batch('{"labels":[1,4,2,2]}', 4, "json"), [1, 4, 2, 2])
        for output in ('{"labels":[true,4,2,2]}', '{"labels":[1,4]}', "1,4,2,2"):
            self.assertEqual(decode_batch(output, 4, "json"), [None] * 4)

    def test_invalid_responses_count_as_errors_but_ambiguous_gold_is_excluded(self):
        gold = {"a": 1, "b": 2, "c": 3, "d": 4, "e": None}
        metrics = quality(gold, {"a": 1, "b": None, "c": 3, "d": 3, "e": 4})
        self.assertEqual(metrics["scored"], 4)
        self.assertEqual(metrics["valid"], 4)
        self.assertEqual(metrics["accuracy"], 0.5)
        self.assertAlmostEqual(metrics["macro_f1"], (1 + 2 / 3) / 4)
        self.assertIsNone(quality({"a": None}, {"a": 1})["accuracy"])

    def test_cascade_replaces_prediction_but_bills_both_calls(self):
        a = {
            "ids": ["x"],
            "model": "small",
            "raw": "1",
            "predicted": [1],
            "input_tokens": 20,
            "output_tokens": 2,
            "wall_s": 0.1,
        }
        b = dict(a, model="large", raw="3", predicted=[3], wall_s=0.4)
        self.assertEqual(predictions([a, b], {"x": 3}, cascade=True), {"x": 3})
        self.assertEqual(resources([a, b])["input_tokens"], 40)
        self.assertEqual(resources([a, b])["wall_s"], 0.5)
        for calls in ([a, b, b], [b, a]):
            with self.assertRaises(ValueError):
                predictions(calls, {"x": 3}, cascade=True)
        with self.assertRaises(ValueError):
            predictions([a, b], {"x": 3})

    def test_window_uses_moscow_time_and_requires_matched_payloads(self):
        before = datetime.fromisoformat("2026-12-09T20:59:30+00:00")
        within = datetime.fromisoformat("2026-12-09T21:00:00+00:00")
        self.assertEqual(seconds_until_window("night", before), 30)
        self.assertEqual(seconds_until_window("night", within), 0)
        self.assertEqual(seconds_until_window("day", within), 36000)
        row = {"model": "m", "ids": ["a"], "request_sha256": "same", "window": "day"}
        match_windows([row], [dict(row, window="night")])
        with self.assertRaises(ValueError):
            match_windows([row], [dict(row, request_sha256="changed", window="night")])

    def test_retry_preserves_network_failure_and_skips_received_answers(self):
        items = [{"id": str(i), "text": f"Example {i}"} for i in range(8)]

        def batch_record(batch, ok):
            payload = make_payload(batch, "m", "plain")
            return {
                "model": "m",
                "window": "day",
                "ids": [r["id"] for r in batch],
                "request_sha256": hashlib.sha256(
                    json.dumps(payload, sort_keys=True).encode()
                ).hexdigest(),
                "attempts": [{"status": 200}]
                if ok
                else [{"network_error": "ReadTimeout"}],
                "wall_s": 4.0,
                "start_utc": "2026-12-09T10:00:00+00:00",
                "load": {},
            }

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "hosted.json"
            first = batch_record(items[:4], True)
            write_json(path, [first, batch_record(items[4:], False)])
            with (
                patch("cloud.splits", return_value={"test": items}),
                patch("cloud.seconds_until_window", return_value=0),
                patch(
                    "cloud.request_batch", return_value=batch_record(items[4:], True)
                ) as incoming,
                redirect_stdout(StringIO()),
            ):
                run("day", {"m": path}, False, "plain", retry_network_errors=True)
                run("day", {"m": path}, False, "plain", retry_network_errors=True)
                incoming.assert_called_once()
            rows = json.loads(path.read_text())
            self.assertEqual(rows[0], first)
            self.assertEqual(
                rows[1]["previous_network_failures"][0]["attempts"],
                [{"network_error": "ReadTimeout"}],
            )

    def test_commercial_cost_is_normalised_per_thousand_examples(self):
        prices = {"usd_per_input_token": "0.000001", "usd_per_output_token": "0.000002"}
        self.assertAlmostEqual(price_per_thousand(240, 24, prices, 24), 0.012)


if __name__ == "__main__":
    unittest.main()
