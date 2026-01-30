import pandas as pd
from src.clustering_model.hdbscan_clustering_model import HDBSCANClusterer
from src.dimensionality_reduction_model.umap_model import UmapModel
from src.embedding_model.base_embedding_model import AbstractEmbeddingModel

import re
import pandas as pd

# Very light sentence splitter (good enough if your text is normal prose)
SENT_RE = re.compile(r'[^.!?]*[.!?]|[^.!?]+$')  # naive splitter

def split_sentences_with_spans(text: str):
    return [(m.start(), m.end(), text[m.start():m.end()].strip())
            for m in SENT_RE.finditer(text)]

# -------- core helpers --------
def build_ws_insensitive_regex(chunk: str) -> re.Pattern:

    tokens = re.findall(r'\S+', chunk.strip())  # split on any whitespace
    pattern = r'\s+'.join(map(re.escape, tokens))
    return re.compile(pattern, re.IGNORECASE | re.DOTALL)

def surrounding_sentences(article: str, chunk: str, window: int = 5):

    if not article or not chunk:
        return (None, None, None)
    chunk = chunk.replace("..", ".")
    regex = build_ws_insensitive_regex(chunk)
    m = regex.search(article)
    if not m:
        return chunk

    start, end = m.span()

    sent_spans = split_sentences_with_spans(article)

    # find which sentences the span touches
    first_idx = next(i for i,(s,e,_) in enumerate(sent_spans) if s <= start < e)
    last_idx  = next(i for i,(s,e,_) in enumerate(sent_spans) if s <  end  <= e)


    left_idx  = max(0, first_idx - window)
    right_idx = min(len(sent_spans) - 1, last_idx + window)

    ctx_start = sent_spans[left_idx][0]
    ctx_end   = sent_spans[right_idx][1]

    return article[ctx_start:ctx_end].strip()

def extract_row(row):
    return pd.Series({'context_block': surrounding_sentences(row['Article'], row['FalseSegment'])})

def process_clustering_data(input_file, output_file, umap_config, hdbscan_config, embedder: AbstractEmbeddingModel):
    # Read the dataset and filter for rows with a positive entailment prediction
    data = pd.read_csv(input_file)
    filtered_data = data[data["predicted_entailment"] == 1]


    filtered_data['BroadChunk'] = filtered_data.apply(extract_row, axis=1)

    # Assemble a new DataFrame containing the text documents, assigning each an ID
    docs = pd.DataFrame({
        "Text": filtered_data["FalseSegment"].tolist(),
        "BroadChunk": filtered_data["BroadChunk"].tolist(),
        "DocID": list(range(len(filtered_data))),
        "Label": None
    })

    # Generate vector representations for each text document
    texts = docs["Text"].tolist()
    embeddings = embedder.generate_embeddings(texts, batch_size=64)

    # Reduce the dimensionality of the embeddings using UMAP
    umap_reducer = UmapModel(**umap_config)
    embeddings_low_dim = umap_reducer.reduce(embeddings.cpu())

    # Cluster the reduced embeddings with HDBSCAN
    clusterer = HDBSCANClusterer(**hdbscan_config)
    cluster_ids, cluster_probs = clusterer.perform_clustering(embeddings_low_dim, docs)

    # Compile the clustering results into a DataFrame and save to CSV
    results = pd.DataFrame({
        'topic': cluster_ids,
        'document': docs["BroadChunk"]
    })
    results.to_csv(output_file, index=False)
