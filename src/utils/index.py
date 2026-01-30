from typing import Optional

import numpy as np
import faiss
from contextlib import nullcontext

try:                     # light, ubiquitous progress bar lib
    from tqdm.auto import tqdm
except ModuleNotFoundError:
    tqdm = lambda *a, **k: nullcontext()      # no-op fallback


class FaissSimilarity:
    def __init__(self, extracted_embeddings):
        # Ensure extracted embeddings are NumPy arrays of type float32
        extracted_embeddings = np.array(extracted_embeddings, dtype=np.float32)

        # Normalize the embeddings to ensure cosine similarity
        self.extracted_embeddings = extracted_embeddings / (
            np.linalg.norm(extracted_embeddings, axis=1, keepdims=True) + 1e-8
        )

        # Build FAISS index
        dimension = self.extracted_embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dimension)  # Inner Product for cosine similarity
        self.index.add(self.extracted_embeddings)  # Add embeddings to the index

    def compute_similarity(
            self,
            original_embeddings: np.ndarray,
            top_k: Optional[int] = None,
            threshold: Optional[float] = None,
            batch_size: int = 1_024,  # you can tune this
            show_progress: bool = True,  # set False to disable the bar
    ) -> np.ndarray:

        # 1 Normalise originals (fast C++ path, fewer temporaries)
        originals = np.asarray(original_embeddings, dtype="float32", order="C").copy()
        faiss.normalize_L2(originals)

        # 2 Defaults & book-keeping
        if top_k is None:
            top_k = self.extracted_embeddings.shape[0]

        out_rows, out_cols, out_sims = [], [], []

        # 3 Stream through the data in RAM-friendly batches
        batch_iter = range(0, len(originals), batch_size)
        if show_progress:
            batch_iter = tqdm(batch_iter, desc="FAISS search", unit="batch")

        for start in batch_iter:
            end = min(start + batch_size, len(originals))  # final partial batch safe
            D, I = self.index.search(originals[start:end], top_k)  # (b, k) sims & ids
            b = D.shape[0]
            row_ids = np.arange(start, start + b, dtype="int32")  # global row indices

            if threshold is None:
                # First column is already the best match
                out_rows.extend(row_ids)
                out_cols.extend(I[:, 0])
                out_sims.extend(D[:, 0])
            else:
                mask = D >= threshold  # (b, k) bool
                has_match = mask.any(axis=1)  # rows that survive
                if not has_match.any():
                    continue

                first_pos = mask.argmax(axis=1)  # first ≥ threshold
                keep_rows = row_ids[has_match]
                keep_cols = I[np.arange(b), first_pos][has_match]
                keep_sims = D[np.arange(b), first_pos][has_match]

                out_rows.extend(keep_rows)
                out_cols.extend(keep_cols)
                out_sims.extend(keep_sims)

        # 4️Stack & cast to one `float32` matrix (same dtype as before)
        result = np.column_stack(
            (np.asarray(out_rows, dtype="int32"),
             np.asarray(out_cols, dtype="int32"),
             np.asarray(out_sims, dtype="float32"))
        )

        return result
