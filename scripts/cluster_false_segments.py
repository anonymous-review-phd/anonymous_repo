import argparse
from src.clustering.cluster_claims import process_clustering_data
from src.embedding_model.salesforce_embedding_model import SalesforceEmbeddingModel

if __name__ == '__main__':
    # Initialize the argument parser
    parser = argparse.ArgumentParser(description="Cluster false segments.")
    parser.add_argument(
        "--input_data",
        type=str,
        default="./data/processed/false_segments.csv",
        help="File path for the input false segments."
    )
    parser.add_argument(
        "--output_data",
        type=str,
        default="./data/processed/clustered_segments.csv",
        help="File path to store the clustered claims."
    )
    parser.add_argument(
        "--umap_parameters",
        type=dict,
        default={"n_components": 256, "n_neighbors": 15},
        help="Configuration parameters for UMAP dimensionality reduction."
    )
    parser.add_argument(
        "--hdbscan_parameters",
        type=dict,
        default={"min_cluster_size": 20, "min_samples": 35},
        help="Configuration parameters for HDBSCAN clustering."
    )

    # Parse the provided arguments
    args = parser.parse_args()

    # Instantiate the embedding model
    embedder = SalesforceEmbeddingModel()

    # Execute the clustering process with the provided configurations
    process_clustering_data(
        input_file=args.input_data,
        output_file=args.output_data,
        umap_config=args.umap_parameters,
        hdbscan_config=args.hdbscan_parameters,
        embedder=embedder
    )
