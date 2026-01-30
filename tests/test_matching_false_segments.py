import pandas as pd
import argparse
import logging
import os
from typing import Optional

from src.embedding_model.jina_embedding_model import JinaEmbeddingModel
from src.identify_segments.extract_passages import match_false_segments

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def run_matching_test(
        ground_truth_path: str,
        verified_claims_path: str,
        output_path: Optional[str] = None
) -> float:
    try:
        # Load the ground truth fact-checking articles
        logger.info(f"Loading ground truth articles from {ground_truth_path}")
        if not os.path.exists(ground_truth_path):
            raise FileNotFoundError(f"Ground truth file not found at {ground_truth_path}")
        news_articles_df = pd.read_csv(ground_truth_path)

        # Load the dataset of verified false claims
        logger.info(f"Loading verified false claims from {verified_claims_path}")
        if not os.path.exists(verified_claims_path):
            raise FileNotFoundError(f"Verified claims file not found at {verified_claims_path}")
        verified_false_claims_df = pd.read_csv(verified_claims_path)

        # Initialize the embedding model
        logger.info("Initializing embedding model...")
        embedding_model = JinaEmbeddingModel()

        # Run the passage extraction pipeline
        logger.info("Extracting passages from news articles...")
        results = match_false_segments(
            verified_false_claims=verified_false_claims_df["claim"].tolist(),
            verified_false_claims_urls=verified_false_claims_df["url"].tolist(),
            news_articles=news_articles_df["content"].tolist(),
            news_articles_urls=news_articles_df["url"].tolist(),
            embedding_model=embedding_model,
            overlap=0,
            passage_size=6
        )

        # Create DataFrame from results and calculate accuracy
        results_df = pd.DataFrame(results)
        results_df["score"] = results_df["PredictedArticleURL"].astype(str) == results_df["ArticleURL"].astype(str)
        map_score = results_df["score"].mean()
        logger.info(f"Results: mMAP@1: {map_score:.4f}")

        # Save results if output path is provided
        if output_path:
            logger.info(f"Saving candidate false segments to {output_path}")
            results_df.to_csv(output_path, index=False)

        return map_score

    except Exception as e:
        logger.error(f"Error in matching test: {e}")
        raise


def main():
    parser = argparse.ArgumentParser(
        description="Test the matching of false segments from news articles."
    )

    parser.add_argument(
        "--ground_truth_fact_checking_articles_path",
        type=str,
        default="./data/gt/testing_news_articles.csv",
        help="Path to the raw fact-checking articles."
    )
    parser.add_argument(
        "--verified_false_claims",
        type=str,
        default="./data/raw/euvsdisinfo.csv",
        help="Path to the raw verified false claims database."
    )
    parser.add_argument(
        "--output_false_segments_candidate_path",
        type=str,
        default="./data/processed/false_segments_candidate_test.csv",
        help="Path to save the candidate false segments."
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging"
    )

    args = parser.parse_args()

    # Set logging level based on verbose flag
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
        logger.debug("Verbose logging enabled")

    try:
        # Run the matching test
        map_score = run_matching_test(
            ground_truth_path=args.ground_truth_fact_checking_articles_path,
            verified_claims_path=args.verified_false_claims,
            output_path=args.output_false_segments_candidate_path
        )

        logger.info(f"✓ Test completed successfully with mMAP@1 score: {map_score:.4f}")

    except Exception as e:
        logger.error(f"Test failed: {e}")
        exit(1)


if __name__ == "__main__":
    main()
