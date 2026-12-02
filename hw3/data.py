import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import numpy as np

CLINC_REVISION = "828f8093932c8fe6ca7936c3d2e52903b1c523de"
CLINC_URL = (
    "https://raw.githubusercontent.com/clinc/oos-eval/"
    f"{CLINC_REVISION}/data/data_full.json"
)
CLINC_SHA256 = (
    "36923c3705a59e08fe9c3883d8bc2dd966ef93e22cb78ac41171782a698d56e0"
)
MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "c9745ed1d9f207416be6d2e6f8de32d1f16199bf"
# The first two intents in each of the ten domains in CLINC's domains.json.
INTENTS = (
    "freeze_account",
    "routing",
    "replacement_card_duration",
    "expiration_date",
    "food_last",
    "confirm_reservation",
    "what_song",
    "play_music",
    "current_location",
    "oil_change_when",
    "plug_type",
    "travel_notification",
    "weather",
    "alarm",
    "pto_request_status",
    "next_holiday",
    "who_made_you",
    "meaning_of_life",
    "change_speed",
    "user_name",
)


@dataclass
class Dataset:
    train: np.ndarray
    test: np.ndarray
    train_labels: np.ndarray | None = None
    test_labels: np.ndarray | None = None


def load_corpus(directory: Path) -> dict:
    path = directory / "clinc150.json"
    if path.exists():
        content = path.read_bytes()
        if hashlib.sha256(content).hexdigest() == CLINC_SHA256:
            return json.loads(content)
    with urlopen(CLINC_URL, timeout=60) as response:
        content = response.read()
    if hashlib.sha256(content).hexdigest() != CLINC_SHA256:
        raise ValueError("Unexpected CLINC150 checksum")
    directory.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=directory) as staging:
        temporary = Path(staging) / path.name
        temporary.write_bytes(content)
        temporary.replace(path)
    return json.loads(content)


def text_embeddings(directory: Path) -> Dataset:
    import torch
    from sentence_transformers import SentenceTransformer

    corpus = load_corpus(directory)
    examples = []
    labels = []
    seen = set()
    for split in ("train", "test"):
        texts, intents = zip(
            *[(t, i) for t, i in corpus[split] if i in INTENTS]
        )
        normalized = {" ".join(text.casefold().split()) for text in texts}
        if len(normalized) != len(texts) or seen & normalized:
            raise ValueError("Repeated utterance in the selected splits")
        seen.update(normalized)
        examples.append(texts)
        labels.append(np.array(intents))

    torch.set_num_threads(2)
    model = SentenceTransformer(MODEL, revision=MODEL_REVISION, device="cpu")
    train, test = [
        model.encode(
            texts,
            batch_size=64,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype(np.float64)
        for texts in examples
    ]
    return Dataset(train, test, *labels)


def synthetic_datasets(
    n_train: int, n_test: int, dimension: int, groups: int, seed: int
) -> tuple[Dataset, Dataset]:
    random_seed, cluster_seed = np.random.SeedSequence(seed).spawn(2)
    random_rng = np.random.default_rng(random_seed)
    scale = 1 / np.sqrt(dimension)
    random = Dataset(
        random_rng.normal(0, scale, size=(n_train, dimension)),
        random_rng.normal(0, scale, size=(n_test, dimension)),
    )
    rng = np.random.default_rng(cluster_seed)
    centers = rng.normal(0, scale, size=(groups, dimension))
    splits = []
    labels = []
    noise = 0.20
    for size in (n_train, n_test):
        group = rng.permutation(np.arange(size) % groups)
        residual = rng.normal(0, scale * noise, size=(size, dimension))
        splits.append((centers[group] + residual) / np.sqrt(1 + noise**2))
        labels.append(group)
    return random, Dataset(*splits, *labels)
