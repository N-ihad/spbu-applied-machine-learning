import argparse
import hashlib
import json
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import requests
from data import splits, write_json
from prompts import BATCH, CLASSES, numbered, parse_reply

MODELS = {
    "llama": "koboldcpp/Llama-3.2-3B-Instruct",
    "qwen": "koboldcpp/Qwen4-35B-A3B",
}
NATIVE = "https://aihorde.net/api/v2"
CHAT = "https://oai.aihorde.net/v1/chat/completions"
MOSCOW = ZoneInfo("Europe/Moscow")
WINDOWS = {"day": (10, 17), "night": (0, 4)}


def seconds_until_window(window: str, now: datetime) -> float:
    local = now.astimezone(MOSCOW)
    opening, closing = WINDOWS[window]
    if opening <= local.hour < closing:
        return 0
    start = local.replace(hour=opening, minute=0, second=0, microsecond=0)
    if local >= start:
        start += timedelta(days=1)
    return (start - local).total_seconds()


def load_snapshot(session: requests.Session, model: str) -> dict:
    try:
        global_load = session.get(f"{NATIVE}/status/performance", timeout=15)
        global_load.raise_for_status()
        models = session.get(
            f"{NATIVE}/status/models", params={"type": "text"}, timeout=15
        )
        models.raise_for_status()
        active = next((m for m in models.json() if m["name"] == model), {})
        stats = global_load.json()
        return {
            "global_requests": stats.get("queued_text_requests"),
            "global_workers": stats.get("text_worker_count"),
            "model_workers": active.get("count", 0),
            "model_queued_tokens": active.get("queued"),
            "model_eta_s": active.get("eta"),
        }
    except requests.RequestException as exc:
        return {"snapshot_error": type(exc).__name__}


def make_payload(items: list[dict], model: str, protocol: str) -> dict:
    instruction = BATCH
    options = {"max_tokens": 32}
    if protocol == "json":
        instruction = (
            CLASSES + " Classify each numbered command. "
            "Return one JSON object with one key, labels. Its value is an array "
            "of integer class IDs in input order, one per command."
        )
        options = {"max_tokens": 128, "response_format": {"type": "json_object"}}
    elif protocol != "plain":
        raise ValueError(f"Unknown protocol: {protocol}")
    messages = [
        {"role": "system", "content": instruction},
        {"role": "user", "content": numbered(items)},
    ]
    return {
        "model": model,
        "messages": messages,
        **options,
        "temperature": 0,
        "stream": False,
    }


def decode_batch(text: str, size: int, protocol: str) -> list:
    if protocol == "plain":
        return parse_reply(text, size)
    if protocol != "json":
        raise ValueError(f"Unknown protocol: {protocol}")
    try:
        result = json.loads(text)
    except ValueError:
        return [None] * size
    if isinstance(result, dict) and set(result) == {"labels"}:
        labels = result["labels"]
        if (
            isinstance(labels, list)
            and len(labels) == size
            and all(type(x) is int and 1 <= x <= 4 for x in labels)
        ):
            return labels
    return [None] * size


def request_batch(
    session: requests.Session, items: list[dict], model: str, protocol: str = "plain"
) -> dict:
    payload = make_payload(items, model, protocol)
    record = {
        "ids": [i["id"] for i in items],
        "model": model,
        "protocol": protocol,
        "request_sha256": hashlib.sha256(
            json.dumps(payload, sort_keys=True).encode()
        ).hexdigest(),
        "load": load_snapshot(session, model),
        "start_utc": datetime.now(UTC).isoformat(),
        "attempts": [],
        "predicted": [None] * len(items),
    }
    start = time.perf_counter()
    for attempt in range(3):
        try:
            response = session.post(CHAT, json=payload, timeout=(10, 180))
        except requests.RequestException as exc:
            record["attempts"].append({"network_error": type(exc).__name__})
            break
        status = response.status_code
        record["attempts"].append({"status": status})
        if status in (429, 503) and attempt < 2:
            delay = response.headers.get("Retry-After")
            if delay is not None and (not delay.isdigit() or int(delay) > 120):
                break
            backoff = max(int(delay or 0), 20 * (attempt + 1))
            record["attempts"][-1]["backoff_s"] = backoff
            time.sleep(backoff)
            continue
        if status == 200:
            result = response.json()
            if result["model"] != model:
                raise ValueError(f"Unexpected model: {result['model']}")
            choice = result["choices"][0]
            text = choice["message"]["content"] or ""
            horde = result.get("x_horde", {})
            record.update(
                raw=text,
                predicted=decode_batch(text, len(items), protocol),
                input_tokens=result["usage"]["prompt_tokens"],
                output_tokens=result["usage"]["completion_tokens"],
                estimated_usage=horde.get("estimated_usage"),
                queue_s=horde.get("queue_wait_seconds"),
                fingerprint=result.get("system_fingerprint"),
                finish=choice.get("finish_reason"),
            )
        else:
            try:
                record["error_code"] = response.json().get("error", {}).get("code")
            except (ValueError, AttributeError):
                pass
        break
    record["wall_s"] = time.perf_counter() - start
    return record


def previous_batches(
    output: Path, model: str, window: str, protocol: str, batches: list
) -> list:
    rows = json.loads(output.read_text()) if output.is_file() else []
    expected = [[i["id"] for i in batch] for batch in batches]
    if [row["ids"] for row in rows] != expected[: len(rows)] or any(
        r["window"] != window
        or r["model"] != model
        or r.get("protocol", "plain") != protocol
        for r in rows
    ):
        raise ValueError("This file belongs to a different experiment")
    for batch, row in zip(batches, rows):
        payload = json.dumps(make_payload(batch, model, protocol), sort_keys=True)
        if row["request_sha256"] != hashlib.sha256(payload.encode()).hexdigest():
            raise ValueError("Existing data use a different request payload")
    return rows


def run(
    window: str,
    outputs: dict[str, Path],
    wait: bool,
    protocol: str,
    retry_network_errors: bool = False,
) -> None:
    test = splits()["test"]
    batches = [test[i : i + 4] for i in range(0, len(test), 4)]
    records = {
        model: previous_batches(path, model, window, protocol, batches)
        for model, path in outputs.items()
    }
    with requests.Session() as session:
        session.headers.update(
            {
                "Client-Agent": "spbu-ml-hw4:1.0:https://github.com/N-ihad/spbu-applied-machine-learning",
                "Authorization": "Bearer 0000000000",
            }
        )
        for index, batch in enumerate(batches):
            order = list(outputs) if index % 2 == 0 else list(reversed(outputs))
            for model in order:
                rows = records[model]
                previous = rows[index] if index < len(rows) else None
                if previous is not None and (
                    not retry_network_errors
                    or "network_error" not in previous["attempts"][-1]
                ):
                    continue
                while delay := seconds_until_window(window, datetime.now(MOSCOW)):
                    if not wait:
                        raise ValueError(f"Outside the {window} window in Moscow")
                    time.sleep(min(delay, 60))
                row = request_batch(session, batch, model, protocol)
                row["window"] = window
                if previous is None:
                    rows.append(row)
                else:
                    if previous["request_sha256"] != row["request_sha256"]:
                        raise ValueError("Cannot retry with a different request")
                    earlier = previous.get("previous_network_failures", [])
                    interruption = {
                        k: previous[k]
                        for k in ("start_utc", "attempts", "wall_s", "load")
                    }
                    row["previous_network_failures"] = [*earlier, interruption]
                    rows[index] = row
                write_json(outputs[model], rows)
                print(
                    f"{window} {model}: {index + 1}/{len(batches)} {row['attempts']}",
                    flush=True,
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=(*MODELS, "both"), default="llama")
    parser.add_argument("--protocol", choices=("plain", "json"), default="plain")
    parser.add_argument("--window", choices=("day", "night"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--retry-network-errors",
        action="store_true",
        help="Retry only requests interrupted before receiving a response. Preserve prior attempts.",
    )
    parser.add_argument(
        "--wait-for-window",
        action="store_true",
        help="Wait for the selected Moscow time window before sending.",
    )
    args = parser.parse_args()
    if args.model == "both" and "{model}" not in str(args.output):
        parser.error("With both models, include {model} in the output filename.")
    names = MODELS if args.model == "both" else [args.model]
    outputs = {MODELS[n]: Path(str(args.output).replace("{model}", n)) for n in names}
    run(
        args.window,
        outputs,
        args.wait_for_window,
        args.protocol,
        args.retry_network_errors,
    )
