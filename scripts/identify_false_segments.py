import argparse

import pandas as pd
import logging

from src.embedding_model.jina_embedding_model import JinaEmbeddingModel
from src.identify_segments.extract_passages import match_false_segments

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Process articles through various stages of filtering, extracting, verifying, and refining.")

    parser.add_argument("--news_articles", type=str, default="./data/raw_bak/sputnik.csv",
                        help="Path to the raw news articles.")
    parser.add_argument("--verified_false_segments", type=str, default="./data/raw/euvsdisinfo.csv",
                        help="Path to the raw verified false segments database.")
    parser.add_argument("--output_false_segments_candidate_path", type=str,
                            default="./data/processed/false_segments_candidate.csv",
                        help="Path to the candidate false segments.")

    args = parser.parse_args()

    llm = None
    # Configure logging
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    # Load datasets
    logging.info("Loading datasets...")
    verified_disinfo_df = pd.read_csv(args.verified_false_segments)
    news_articles_df = pd.read_csv(args.news_articles)

    # Initialize the embedding model
    logging.info("Initializing embedding model...")
    embedding_model = JinaEmbeddingModel()

    # Run the passage extraction pipeline
    logging.info("Extracting passages from news articles...")
    results = match_false_segments(
        verified_false_claims=verified_disinfo_df["claim"].tolist(),
        verified_false_claims_urls=verified_disinfo_df["url"].tolist(),
        news_articles=news_articles_df["content_dec"].tolist(),
        news_articles_urls=news_articles_df["url"].tolist(),
        embedding_model=embedding_model,
        passage_size=6,
        overlap=0
    )
    results_df = pd.DataFrame(results)
    results_df.to_csv(args.output_false_segments_candidate_path, index=False)
