import argparse

from src.generative_model.openai_generative_model import OpenAIGenerativeModel
from src.narratives.derive_narratives import run_narrative_derivation

if __name__ == "__main__":
    # Set up the argument parser for deriving narratives
    parser = argparse.ArgumentParser(
        description="Extract disinformation narratives from the clustered segments dataset."
    )
    parser.add_argument(
        "--clustered_file",
        type=str,
        default="./data/processed/clustered_segments.csv",
        help="CSV file path containing clustered segments."
    )
    parser.add_argument(
        "--narrative_csv",
        type=str,
        default="./data/processed/predicted_narratives_ds.csv",
        help="Destination CSV file to save the derived narratives."
    )
    parser.add_argument(
        "--narrative_text",
        type=str,
        default="./data/processed/predicted_narratives.txt",
        help="Destination text file to save the predicted narratives."
    )
    parser.add_argument(
        "--api_key",
        type=str,
        required=True,
        help="API key for the OpenAI generative model."
    )

    # Parse the command-line arguments
    args = parser.parse_args()
    # Initialize the generative model with the provided API key.
    gen_model = OpenAIGenerativeModel(args.api_key, model_name="gpt-4o")

    # Call the narrative derivation function with the provided arguments
    run_narrative_derivation(
        input_csv=args.clustered_file,
        output_csv=args.narrative_csv,
        output_txt=args.narrative_text,
        gen_model=gen_model
    )
