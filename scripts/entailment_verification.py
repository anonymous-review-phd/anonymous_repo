import argparse

import pandas as pd
import logging

from src.identify_segments.entailment_verification import handle_entailment_verification
from src.generative_model.openai_generative_model import OpenAIGenerativeModel

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Process entailment verification.")


    parser.add_argument("--output_false_segments_candidate_path", type=str,
                        default="./data/processed/false_segments_candidate.csv",
                        help="Path to the candidate false segments.")
    parser.add_argument("--output_false_segments_path", type=str,
                        default="./data/processed/false_segments.csv",
                        help="Path to the false segments.")
    parser.add_argument("--api_key", type=str, help="API key for generative model.",
                        required=True)

    args = parser.parse_args()

    llm = OpenAIGenerativeModel(args.api_key)
    # Configure logging
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")


    handle_entailment_verification(args.output_false_segments_candidate_path, args.output_false_segments_path, llm)