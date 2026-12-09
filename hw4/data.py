import argparse
import hashlib
import json
import shutil
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
INTENTS = ("alarm_set", "alarm_query", "calendar_set", "calendar_query")
ARCHIVE_URL = (
    "https://amazon-massive-nlu-dataset.s3.amazonaws.com/"
    "amazon-massive-dataset-1.1.tar.gz"
)
ARCHIVE_SHA = "4cba5faa11c71437928e17cb1b9b3d8b8e727e7ea363a3a9a8045e19c0491577"
RUSSIAN_SHA = "af7367861ea21c1d69a084b290145815f7eaf82dcdc43b7ab572b993f9b2a69d"
ASSETS = {
    "ponytail.md": (
        (
            "https://raw.githubusercontent.com/DietrichGebert/ponytail/"
            "ebd8654c2c627f721eb8f9c0d1bd4090a29f9e10/skills/ponytail/SKILL.md"
        ),
        "9badd22a32e19cb884e46dfa8d3aae82bb81dfa5484105b8b4f0262df823a509",
    ),
    "caveman.md": (
        (
            "https://raw.githubusercontent.com/JuliusBrussee/caveman/"
            "c5fea1e0b4f1a619f1c92f0ca5faa78d746bff97/skills/caveman/SKILL.md"
        ),
        "415d43518f2b1a9498c15a445d4657117b129ee5e81b19454ce348439cc6672b",
    ),
    "qwen-small.gguf": (
        (
            "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/"
            "9217f5db79a29953eb74d5343926648285ec7e67/"
            "qwen2.5-0.5b-instruct-q4_k_m.gguf"
        ),
        "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db",
    ),
    "qwen-large.gguf": (
        (
            "https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/"
            "7dabda4d13d513e3e842b20f0d435c732f172cbe/"
            "qwen2.5-3b-instruct-q4_k_m.gguf"
        ),
        "626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d",
    ),
}


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download(path: Path, url: str, expected: str) -> None:
    if path.is_file() and digest(path) == expected:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as staging:
        temporary = Path(staging) / path.name
        with urlopen(url, timeout=90) as src, temporary.open("wb") as dst:
            shutil.copyfileobj(src, dst)
        if digest(temporary) != expected:
            raise ValueError(f"Unexpected digest for {path.name}")
        temporary.replace(path)


def corpus() -> list[dict]:
    path = DATA / "ru-RU.jsonl"
    if not path.is_file() or digest(path) != RUSSIAN_SHA:
        DATA.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=DATA) as staging:
            archive = Path(staging) / "massive.tar.gz"
            download(archive, ARCHIVE_URL, ARCHIVE_SHA)
            with tarfile.open(archive) as bundle:
                member = bundle.extractfile("1.1/data/ru-RU.jsonl")
                content = member.read()
            if hashlib.sha256(content).hexdigest() != RUSSIAN_SHA:
                raise ValueError("Unexpected Russian corpus")
            temporary = Path(staging) / path.name
            temporary.write_bytes(content)
            temporary.replace(path)
    return [json.loads(line) for line in path.read_text().splitlines()]


def splits() -> dict[str, list[dict]]:
    """Reserve test utterances first. Expose public labels only on train/dev."""

    def rank(row: dict, salt: str) -> bytes:
        return hashlib.sha256(f"42/{salt}/{row['id']}".encode()).digest()

    source = corpus()
    seen = set()
    result = {}
    for partition, count in (("test", 6), ("dev", 5), ("train", 6)):
        chosen = []
        for label, intent in enumerate(INTENTS, 1):
            pool = (
                r
                for r in source
                if r["partition"] == partition and r["intent"] == intent
            )
            added = 0
            for row in sorted(pool, key=lambda r: rank(r, partition)):
                normalized = " ".join(row["utt"].lower().split())
                if normalized in seen:
                    continue
                seen.add(normalized)
                item = {"id": str(row["id"]), "text": row["utt"]}
                if partition != "test":
                    item["label"] = label
                chosen.append(item)
                added += 1
                if added == count:
                    break
            if added != count:
                raise ValueError(f"Too few distinct {intent} items in {partition}")
        result[partition] = sorted(chosen, key=lambda r: rank(r, "order"))
    return result


def write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as staging:
        temp = Path(staging) / path.name
        temp.write_text(
            json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        )
        temp.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--assets",
        action="store_true",
        help="Download model weights and wrapper texts.",
    )
    args = parser.parse_args()
    samples = splits()
    if args.assets:
        for name, (url, checksum) in ASSETS.items():
            download(DATA / name, url, checksum)
    for index, item in enumerate(samples["test"], 1):
        print(f"{index:02}. {item['text']}")
