import logging
from collections import defaultdict
from typing import List, Optional, Tuple, Dict

import nltk
from tqdm import tqdm

from src.embedding_model.base_embedding_model import AbstractEmbeddingModel

from src.utils.index import FaissSimilarity

import numpy as np

from src.utils.preprocess import map_articles_to_passages, generate_all_candidate_segments, get_or_compute

nltk.download("punkt", quiet=True)

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
SIM_THRESHOLD_PERM = 0.60


def match_false_segments(
        verified_false_claims: List[str],
        news_articles: List[str],
        embedding_model: AbstractEmbeddingModel,
        passage_size: int = 6,
        overlap: int = 0,
        verified_false_claims_urls: Optional[List[str]] = None,
        news_articles_urls: Optional[List[str]] = None,
        cache_dir: str = ".embedding_cache",
) -> List[dict]:
    # Passages & segments
    passages, passage2article_map, article2passage_map = map_articles_to_passages(
        news_articles, passage_size, overlap
    )
    segments, segment2passage = generate_all_candidate_segments(passages)

    # Embeddings
    segments_emb = get_or_compute(segments, embedding_model, cache_dir, "segments")
    claims_emb = get_or_compute(verified_false_claims, embedding_model, cache_dir, "claims")

    # Similarities
    faiss_sim = FaissSimilarity(claims_emb)
    sim_rows = faiss_sim.compute_similarity(segments_emb, threshold=SIM_THRESHOLD_PERM)

    rows_by_chunk: Dict[int, List[Tuple[int, int, float]]] = defaultdict(list)
    for seg_idx, claim_idx, score in sim_rows:
        rows_by_chunk[segment2passage[int(seg_idx)]].append((int(seg_idx), int(claim_idx), float(score)))

    permutation_idx: Dict[int, Tuple[str, Dict[int, str], np.ndarray, Dict[int, str]]] = {}
    results: List[dict] = []

    for art_idx, article in enumerate(tqdm(news_articles, desc="Searching for false segments")):
        sim_rows_art = [r for cid in article2passage_map[art_idx] for r in rows_by_chunk.get(cid, [])]
        if not sim_rows_art:
            continue

        sim_rows_art.sort(key=lambda r: r[2], reverse=True)

        # Store rich info (kept for functionality parity)
        permutation_idx[art_idx] = (
            article,
            {r[0]: segments[r[0]] for r in sim_rows_art},
            np.array(sim_rows_art),
            {r[1]: verified_false_claims[r[1]] for r in sim_rows_art},
        )

        top_seg, top_claim, top_score = sim_rows_art[0]
        entry = {
            "Article": article,
            "FalseClaim": verified_false_claims[top_claim],
            "FalseSegment": segments[top_seg],
            "Score": top_score,
        }
        if verified_false_claims_urls is not None:
            entry["PredictedArticleURL"] = verified_false_claims_urls[top_claim]
        if news_articles_urls is not None:
            entry["ArticleURL"] = news_articles_urls[art_idx]
        results.append(entry)

    return results
