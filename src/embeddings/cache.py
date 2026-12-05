import hashlib
import json
import logging
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


LOGGER = logging.getLogger(__name__)
CHUNK_SIZE = 4096


def embedding_chunks(texts, config: dict, directory: Path):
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
    key = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
    directory = directory / key
    directory.mkdir(parents=True, exist_ok=True)

    encoder = None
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
