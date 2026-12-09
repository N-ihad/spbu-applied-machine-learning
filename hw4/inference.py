import math
import socket
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path

import requests
from data import DATA


class Client:
    def __init__(self, name: str, address: str, session: requests.Session):
        self.name = name
        self.address = address
        self.session = session

    def chat(
        self,
        messages: list[dict],
        limit: int = 48,
        rules: str | None = None,
        confidence: bool = False,
        temperature: float = 0.0,
        seed: int = 42,
    ) -> dict:
        payload = {
            "model": self.name,
            "messages": messages,
            "temperature": temperature,
            "seed": seed,
            "max_tokens": limit,
            "cache_prompt": False,
        }
        if rules is not None:
            payload["grammar"] = rules
        if confidence:
            payload["logprobs"] = True
            payload["top_logprobs"] = 4
        start = time.perf_counter()
        response = self.session.post(
            self.address + "/v1/chat/completions", json=payload, timeout=(5, 180)
        )
        elapsed = time.perf_counter() - start
        if not response.ok:
            raise RuntimeError(
                f"llama-server {response.status_code}: {response.text[:350]}"
            )
        result = response.json()
        usage = result["usage"]
        choice = result["choices"][0]
        item = {
            "model": self.name,
            "raw": choice["message"]["content"] or "",
            "input_tokens": usage["prompt_tokens"],
            "output_tokens": usage["completion_tokens"],
            "cached_tokens": usage.get("prompt_tokens_details", {}).get(
                "cached_tokens"
            ),
            "wall_s": elapsed,
            "finish": choice["finish_reason"],
        }
        if confidence:
            first = choice["logprobs"]["content"][0]
            item["digit_probability"] = math.exp(first["logprob"])
        return item


@contextmanager
def local_model(binary: Path, name: str, log_dir: Path):
    weights = DATA / f"qwen-{name}.gguf"
    if not weights.is_file():
        raise FileNotFoundError(
            f"{weights.name} is missing. Run python data.py --assets."
        )
    with socket.socket() as reserved:
        reserved.bind(("127.0.0.1", 0))
        port = reserved.getsockname()[1]
    address = f"http://127.0.0.1:{port}"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"server-{name}.log"
    cmd = [
        str(binary.resolve()),
        "--model",
        str(weights),
        "--alias",
        name,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--parallel",
        "1",
        "--ctx-size",
        "8192",
        "--threads",
        "4",
        "--gpu-layers",
        "99",
        "--cache-ram",
        "0",
        "--no-webui",
    ]
    with log_path.open("w") as log, requests.Session() as session:
        process = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        try:
            client = Client(name, address, session)
            deadline = time.monotonic() + 90
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError(f"Server exited during startup. See {log_path}")
                try:
                    if session.get(address + "/health", timeout=2).ok:
                        break
                except requests.ConnectionError:
                    pass
                time.sleep(0.25)
            else:
                raise TimeoutError(f"Server did not start. See {log_path}")
            client.chat([{"role": "user", "content": "Reply OK."}], limit=3)
            yield client
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
