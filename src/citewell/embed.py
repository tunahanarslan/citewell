"""Text to vectors, on the CPU, with a small local model. Nothing is sent to an outside service."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from fastembed import TextEmbedding
from huggingface_hub import snapshot_download

# BAAI/bge-small-en-v1.5 (MIT licence) in ONNX form, quantized. The revision is pinned so that
# a new upload of the model cannot silently change the search results.
MODEL_NAME = "BAAI/bge-small-en-v1.5"
MODEL_REPO = "Qdrant/bge-small-en-v1.5-onnx-Q"
MODEL_REVISION = "aa8f8b060edb00e03bfdd08813a2949946c8ba55"
MODEL_ID = f"{MODEL_REPO}@{MODEL_REVISION[:12]}"
DIMENSIONS = 384
# More threads than this made embedding slower on a 6 core laptop CPU.
THREADS = 4
# The model card asks for this text in front of questions, but not in front of passages.
QUESTION_PREFIX = "Represent this sentence for searching relevant passages: "


def download_model(model_dir: Path) -> Path:
    options = {"repo_id": MODEL_REPO, "revision": MODEL_REVISION, "cache_dir": model_dir}
    try:
        return Path(snapshot_download(**options, local_files_only=True))
    except FileNotFoundError:
        return Path(snapshot_download(**options))


class Embedder:
    def __init__(self, model_dir: Path) -> None:
        self._model = TextEmbedding(
            MODEL_NAME, specific_model_path=str(download_model(model_dir)), threads=THREADS
        )

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """One row per text. Rows have length 1, so a dot product is the cosine similarity."""
        if not texts:
            return np.empty((0, DIMENSIONS), dtype=np.float32)
        # One text per batch: no padding, so a vector never depends on the texts next to it.
        vectors = np.array(list(self._model.embed(list(texts), batch_size=1)), dtype=np.float32)
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    def embed_question(self, question: str) -> np.ndarray:
        return self.embed([QUESTION_PREFIX + question])[0]
