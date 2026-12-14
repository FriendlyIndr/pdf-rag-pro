import numpy as np
from sentence_transformers import SentenceTransformer
from app.config import EMBEDDING_MODEL

_model = None

def get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBEDDING_MODEL)
    return _model

def encode_texts(texts: list[str]) -> np.ndarray:
    vectors = get_model().encode(
        texts,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return np.asarray(vectors, dtype=np.float32)

def encode_query(text: str) -> np.ndarray:
    return encode_texts([text])
