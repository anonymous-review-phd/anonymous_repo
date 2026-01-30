from collections import defaultdict
from typing import List, Tuple, Any, Generator

from tqdm import tqdm

from nltk.tokenize import sent_tokenize

import hashlib, json
from pathlib import Path
from typing import Sequence
import numpy as np
from numpy.typing import NDArray


def split_into_overlapping_segments(sentences: List[str], passage_size: int, overlap: int) -> Generator[str, Any, None]:
    for i in range(0, len(sentences), passage_size - overlap):
        yield " ".join(sentences[i: i + passage_size])


def map_articles_to_passages(articles: List[str], passage_size: int, overlap: int):
    all_passages = []
    passage2article, article2passage = {}, defaultdict(list)

    for p_idx, article in tqdm(
            enumerate(articles), total=len(articles), desc="Mapping articles↔segments"
    ):
        for chunk in split_into_overlapping_segments(sent_tokenize(article), passage_size, overlap):
            c_idx = len(all_passages)
            all_passages.append(chunk)
            passage2article[c_idx] = p_idx
            article2passage[p_idx].append(c_idx)

    return all_passages, passage2article, article2passage


def generate_adjacent_segments(passage):
    # Split into sentences
    raw_sentences = sent_tokenize(passage)

    # Join sentences shorter than or equal to 5 words with the previous one
    sentences = []
    buffer = ""
    for sentence in raw_sentences:
        if len(sentence.split()) > 5:
            if buffer:
                sentence = f"{buffer}. {sentence}"
                buffer = ""
            sentences.append(sentence)
        else:
            buffer = f"{buffer}. {sentence}".strip(". ") if buffer else sentence

    # Add any remaining buffer as a final sentence
    if buffer:
        sentences.append(buffer)

    if len(sentences) <= 1:
        return [passage]

    return [
        '. '.join(sentences[i:i + length])
        for length in range(1, len(sentences) + 1)
        for i in range(len(sentences) - length + 1)
    ]


def generate_all_candidate_segments(
        all_passages: List[str]) -> Tuple[List[str], List[int]]:
    segments, segment2passage = [], []
    for cid in tqdm(set(range(len(all_passages))), desc="Generating permutations"):
        cid = int(cid)
        perms = generate_adjacent_segments(all_passages[cid])
        segments.extend(perms)
        segment2passage.extend([cid] * len(perms))
    return segments, segment2passage


def _fingerprint(data: Sequence[str], extra=None) -> str:
    payload = {"data": list(data), "extra": extra}
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()
    return hashlib.sha1(raw).hexdigest()[:16]


def get_or_compute(
        texts: Sequence[str],
        model,
        cache_dir,
        tag: str,
        batch_size: int = 128,
) -> NDArray[np.float32]:
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    fp = cache_dir / f"{tag}_{_fingerprint(texts, tag)}.npy"
    if fp.exists():
        return np.load(fp, mmap_mode="r")

    emb = model.generate_embeddings(texts, batch_size=batch_size)
    np.save(fp, emb.astype(np.float32, copy=False))
    return emb
