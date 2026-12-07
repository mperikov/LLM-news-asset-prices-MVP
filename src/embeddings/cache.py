import hashlib
import json
import logging
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


LOGGER = logging.getLogger(__name__)
CHUNK_SIZE = 4096


class FinBERTEncoder:
    def __init__(self, settings, device=None):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.settings = settings
        self.tokenizer = AutoTokenizer.from_pretrained(
            settings["model"], revision=settings["revision"]
        )
        self.model = AutoModel.from_pretrained(
            settings["model"], revision=settings["revision"]
        ).to(self.device).eval()

    def encode(self, texts, batch_size):
        torch = self.torch
        vectors = []
        with torch.inference_mode():
            for start in range(0, len(texts), batch_size):
                batch = [self.settings["prefix"] + text for text in texts[start : start + batch_size]]
                tokens = self.tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=self.settings["max_length"],
                    return_tensors="pt",
                ).to(self.device)
                fp16 = self.settings.get("fp16", False) and self.device.startswith("cuda")
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=fp16):
                    hidden = self.model(**tokens).last_hidden_state[:, 0, :].float()
                if self.settings["normalize"]:
                    hidden = torch.nn.functional.normalize(hidden, dim=1)
                vectors.append(hidden.cpu().numpy())
        return np.concatenate(vectors, axis=0)


def embedding_chunks(texts, config: dict, directory: Path, *, encoder_state=None):
    """Yield (row offset, float32 vectors, cache hit) in input order."""
    settings = {
        "format": 1,
        "model": config["model"],
        "revision": config["revision"],
        "normalize": config["normalize"],
        "prefix": config.get("prefix", ""),
        "dimension": config["dimension"],
    }
    if not settings["revision"]:
        raise ValueError("embedding.revision must identify a fixed model revision")
    if config.get("backend", "sentence-transformers") != "sentence-transformers":
        raise ValueError("Expected the SentenceTransformers backend")
    key = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
    directory = directory / key
    directory.mkdir(parents=True, exist_ok=True)

    encoder = None if encoder_state is None else encoder_state.get(key)
    for offset in range(0, len(texts), CHUNK_SIZE):
        batch = texts.iloc[offset : offset + CHUNK_SIZE].tolist()
        digest = hashlib.sha256(json.dumps(batch, ensure_ascii=False).encode()).hexdigest()
        path = directory / f"{digest}.npy"
        shape = (len(batch), settings["dimension"])
        try:
            vectors = np.load(path, allow_pickle=False)
            hit = vectors.shape == shape and vectors.dtype == np.float32
        except (OSError, ValueError, EOFError):
            hit = False

        if not hit:
            if encoder is None:
                from sentence_transformers import SentenceTransformer

                encoder = SentenceTransformer(
                    settings["model"],
                    revision=settings["revision"],
                    device=config.get("device"),
                    trust_remote_code=False,
                )
                if encoder_state is not None:
                    encoder_state[key] = encoder
            LOGGER.info("Encoding articles %d–%d of %d", offset + 1, offset + len(batch), len(texts))
            vectors = encoder.encode(
                batch,
                prompt=settings["prefix"],
                batch_size=config["batch_size"],
                normalize_embeddings=settings["normalize"],
                convert_to_numpy=True,
                precision="float32",
                show_progress_bar=False,
            )
            if vectors.shape != shape or vectors.dtype != np.float32:
                raise ValueError(f"Expected float32 embeddings of shape {shape}, got {vectors.shape}")
            with NamedTemporaryFile(dir=directory, delete=False) as file:
                temporary = Path(file.name)
            try:
                with temporary.open("wb") as file:
                    np.save(file, vectors, allow_pickle=False)
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
        yield offset, vectors, hit


def daily_chunks(texts, indices, config: dict, directory: Path, encoder_state):
    """Yield (session indices, partial sums, cache hit)."""
    settings = dict(config)
    settings.setdefault("prefix", "")
    settings.setdefault("max_length", 128)
    key = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
    directory = directory / key
    directory.mkdir(parents=True, exist_ok=True)
    chunk_size = int(settings.get("checkpoint_size", CHUNK_SIZE))
    for offset in range(0, len(texts), chunk_size):
        batch = texts.iloc[offset : offset + chunk_size].tolist()
        ids = np.asarray(indices[offset : offset + len(batch)], dtype=np.int64)
        digest = hashlib.sha256(json.dumps(batch, ensure_ascii=False).encode() + ids.tobytes()).hexdigest()
        path = directory / (digest + ".npz")
        days, inverse = np.unique(ids, return_inverse=True)
        try:
            with np.load(path, allow_pickle=False) as saved:
                sums = saved["sums"]
            if sums.shape != (len(days), settings["dimension"]) or not np.isfinite(sums).all():
                raise ValueError("Invalid checkpoint")
            hit = True
        except (OSError, ValueError, KeyError, EOFError):
            hit = False
            if key not in encoder_state:
                encoder_state[key] = FinBERTEncoder(settings, settings.get("device"))
            LOGGER.info("Encoding articles %d-%d of %d", offset + 1, offset + len(batch), len(texts))
            vectors = encoder_state[key].encode(batch, settings["batch_size"])
            if vectors.shape != (len(batch), settings["dimension"]) or not np.isfinite(vectors).all():
                raise ValueError("Invalid FinBERT vectors")
            sums = np.zeros((len(days), settings["dimension"]), dtype=np.float64)
            np.add.at(sums, inverse, vectors)
            with NamedTemporaryFile(dir=directory, delete=False) as file:
                temporary = Path(file.name)
            try:
                with temporary.open("wb") as file:
                    np.savez_compressed(file, sums=sums)
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
        yield days, sums, hit
