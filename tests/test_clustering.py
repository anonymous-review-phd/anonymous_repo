import os
import argparse
import pandas as pd
import logging
import numpy as np
from typing import Dict, List, Tuple, Any, Optional

from src.clustering_model.hdbscan_clustering_model import HDBSCANClusterer
from src.dimensionality_reduction_model.umap_model import UmapModel
from src.embedding_model.salesforce_embedding_model import SalesforceEmbeddingModel
from src.utils.preprocess import get_or_compute
from src.utils.utils import calculate_silhouette_score

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def load_and_preprocess_data(false_segments_path: str) -> pd.DataFrame:
    try:
        logger.info(f"Loading false segments from {false_segments_path}")

        if not os.path.exists(false_segments_path):
            raise FileNotFoundError(
                f"Dataset not found at '{false_segments_path}'.\n"
                "Ensure the following scripts have been executed in order:\n"
                "1. scripts/identify_false_segments.py\n"
                "2. scripts/entailment_verification.py\n"
                "Refer to the README for detailed instructions."
            )

        df = pd.read_csv(false_segments_path)
        logger.info(f"Loaded {len(df)} rows from {false_segments_path}")

        # Check required column exists
        if "predicted_entailment" not in df.columns:
            raise ValueError(
                f"'predicted_entailment' column not found in {false_segments_path}.\n"
                "Make sure the entailment verification script has completed successfully."
            )

        # Filter to keep only predicted_entailment == 1
        df = df[df["predicted_entailment"] == 1]
        logger.info(f"Filtered to {len(df)} rows with predicted_entailment == 1")

        return df

    except Exception as e:
        logger.error(f"Error loading and preprocessing data: {e}")
        raise


def prepare_documents(false_segments_df: pd.DataFrame) -> pd.DataFrame:
    try:
        logger.info("Preparing documents for clustering")
        documents = []
        for row in false_segments_df.itertuples():
            if isinstance(row.FalseSegment, str):
                documents.append({"Document": row.FalseSegment, "ID": row.Index})

        result_df = pd.DataFrame(documents)
        logger.info(f"Prepared {len(result_df)} documents for clustering")
        return result_df

    except Exception as e:
        logger.error(f"Error preparing documents: {e}")
        raise


def perform_clustering(
        param_grid: Dict[str, List[int]],
        embeddings: np.ndarray,
        documents: pd.DataFrame,
        output_file: str
) -> None:
    try:
        logger.info(
            f"Starting clustering with {len(param_grid['min_cluster_size']) * len(param_grid['min_samples'])} parameter combinations")

        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(output_file), exist_ok=True)

        with open(output_file, "a") as f:
            for n_components in param_grid["n_components"]:
                for n_neighbors in param_grid["n_neighbors"]:
                    logger.info(f"Reducing dimensionality with n_components={n_components}, n_neighbors={n_neighbors}")
                    try:
                        dimensionality_reduction_model = UmapModel(n_components=n_components, n_neighbors=n_neighbors)
                        reduced_embeddings = dimensionality_reduction_model.reduce(embeddings)

                        for min_cluster_size in param_grid["min_cluster_size"]:
                            for min_samples in param_grid["min_samples"]:
                                logger.info(
                                    f"Clustering with min_cluster_size={min_cluster_size}, min_samples={min_samples}")
                                try:
                                    clustering_model = HDBSCANClusterer(min_cluster_size=min_cluster_size,
                                                                        min_samples=min_samples)
                                    topics, prob = clustering_model.perform_clustering(reduced_embeddings, documents)
                                    sil_score = calculate_silhouette_score(reduced_embeddings, topics)
                                    result = (f"min_cluster_size={min_cluster_size}, min_samples={min_samples}, "
                                              f"silhouette_score={sil_score}\n")
                                    logger.info(result.strip())
                                    f.write(result)
                                except Exception as e:
                                    logger.error(
                                        f"Error in clustering with min_cluster_size={min_cluster_size}, min_samples={min_samples}: {e}")
                    except Exception as e:
                        logger.error(
                            f"Error in dimensionality reduction with n_components={n_components}, n_neighbors={n_neighbors}: {e}")

        logger.info(f"Clustering results saved to {output_file}")

    except Exception as e:
        logger.error(f"Error performing clustering: {e}")
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description="Run clustering pipeline.")

    parser.add_argument(
        "--false_segments",
        type=str,
        default="./data/processed/false_segments.csv",
        help="Path to the false segments."
    )
    parser.add_argument(
        "--embedding_cache_dir_paths",
        type=str,
        default=".embedding_cache",
        help="Path to save or embeddings cache directory."
    )
    parser.add_argument(
        "--embedding_model_name",
        type=str,
        default="Salesforce/SFR-Embedding-2_R",
        help="Name of the embedding model to use."
    )
    parser.add_argument(
        "--clustering_output_file",
        type=str,
        default="./data/results/clustering_results.txt",
        help="Path to save clustering results."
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
        # Load and preprocess data
        logger.info("Starting clustering pipeline")
        false_segments_df = load_and_preprocess_data(args.false_segments)

        # Extract false segments and initialize embedding model
        false_segments = false_segments_df['FalseSegment'].tolist()
        logger.info(f"Initializing embedding model: {args.embedding_model_name}")
        embedding_model = SalesforceEmbeddingModel(model_name=args.embedding_model_name)

        # Load or generate embeddings
        logger.info("Loading or generating embeddings")
        embeddings = get_or_compute(
            false_segments,
            embedding_model,
            args.embedding_cache_dir_paths,
            "clustering_false_segments"
        )
        logger.info(f"Generated embeddings with shape {embeddings.shape}")

        # Prepare documents
        documents = prepare_documents(false_segments_df)

        # Define parameter grid for clustering
        param_grid = {
            "min_cluster_size": [10, 15, 20, 25, 30, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 100],
            "min_samples": [10, 15, 20, 25, 30, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 100],
            "n_components": [256],
            "n_neighbors": [15],
        }

        # Perform clustering
        perform_clustering(param_grid, embeddings, documents, args.clustering_output_file)
        logger.info("Clustering pipeline completed successfully")

    except Exception as e:
        logger.error(f"Error in clustering pipeline: {e}")
        exit(1)


if __name__ == "__main__":
    main()
