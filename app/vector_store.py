import numpy as np
import faiss
from app.database import get_connection

class VectorStore:
    """Rebuildable FAISS index; SQLite remains the durable source of truth."""

    def __init__(self):
        self.index = None
        self.row_ids = []
        self.dimension = None
        self.rebuild()

    def rebuild(self):
        with get_connection() as conn:
            rows = conn.execute(
                "SELECT id, embedding FROM chunks ORDER BY id"
            ).fetchall()

        if not rows:
            self.index = None
            self.row_ids = []
            self.dimension = None
            return

        vectors = [
            np.frombuffer(row["embedding"], dtype=np.float32).copy()
            for row in rows
        ]
        matrix = np.vstack(vectors).astype(np.float32)
        self.dimension = matrix.shape[1]
        self.index = faiss.IndexFlatIP(self.dimension)
        self.index.add(matrix)
        self.row_ids = [int(row["id"]) for row in rows]

    def search(self, query_vector: np.ndarray, top_k: int, allowed_ids=None):
        if self.index is None or not self.row_ids:
            return []

        # If filtering by document, search candidate vectors from SQLite.
        if allowed_ids is not None:
            if not allowed_ids:
                return []
            placeholders = ",".join("?" for _ in allowed_ids)
            with get_connection() as conn:
                rows = conn.execute(
                    f"""SELECT id, embedding FROM chunks
                        WHERE document_id IN ({placeholders}) ORDER BY id""",
                    allowed_ids,
                ).fetchall()
            if not rows:
                return []
            matrix = np.vstack([
                np.frombuffer(row["embedding"], dtype=np.float32).copy()
                for row in rows
            ]).astype(np.float32)
            local_index = faiss.IndexFlatIP(matrix.shape[1])
            local_index.add(matrix)
            scores, positions = local_index.search(query_vector, min(top_k, len(rows)))
            ids = [int(rows[int(pos)]["id"]) for pos in positions[0] if pos >= 0]
        else:
            scores, positions = self.index.search(
                query_vector, min(top_k, len(self.row_ids))
            )
            ids = [
                self.row_ids[int(pos)] for pos in positions[0] if pos >= 0
            ]

        return [(chunk_id, float(score)) for chunk_id, score in zip(ids, scores[0])]
