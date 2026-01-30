import argparse
import os
import pandas as pd
import logging
from typing import Dict, Any, Tuple, List

from src.identify_segments.entailment_verification import process_entailment_verification
from src.generative_model.openai_generative_model import OpenAIGenerativeModel
from src.prompts.entailment_verification import entailment_verification
from src.utils.utils import calculate_false_class_metrics

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def evaluate_entailment_verification(entailment_verification_path: str, models: Dict[str, Any]) -> Dict[str, pd.DataFrame]:
    try:
        # Check if the file exists
        if not entailment_verification_path or not os.path.exists(entailment_verification_path):
            raise FileNotFoundError(
                f"Claims classification file not found: {entailment_verification_path}\n"
                "Ensure the ground truth data is available and correctly specified."
            )

        # Load the dataset
        logger.info(f"Loading dataset from {entailment_verification_path}")
        df = pd.read_csv(entailment_verification_path)
        results = {}

        # Process the dataset with each model
        for model_name, llm in models.items():
            logger.info(f"Processing dataset using {model_name}...")
            try:
                df_model = process_entailment_verification(df.copy(), llm, entailment_verification)
                output_file = f"results_{model_name.replace(' ', '_')}.csv"
                df_model.to_csv(output_file, index=False)
                logger.info(f"Saved results to {output_file}")
                results[model_name] = df_model
            except Exception as e:
                logger.error(f"Error processing dataset with {model_name}: {e}")
                continue

        # Calculate and display metrics for each model
        for model_name, df_model in results.items():
            try:
                precision, recall, f1 = calculate_false_class_metrics(
                    df_model['label'].tolist(),
                    df_model['predicted_entailment'].tolist()
                )
                logger.info(f"\nEvaluation Metrics for {model_name}:")
                logger.info(f"Precision: {precision:.4f}")
                logger.info(f"Recall:    {recall:.4f}")
                logger.info(f"F1 Score:  {f1:.4f}")
            except Exception as e:
                logger.error(f"Error calculating metrics for {model_name}: {e}")

        return results

    except Exception as e:
        logger.error(f"Error in entailment verification evaluation: {e}")
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate entailment verification.")
    parser.add_argument(
        "--api_key", 
        type=str, 
        help="API key for the OpenAI generative model.", 
        required=False
    )
    parser.add_argument(
        "--entailment_verification_path", 
        type=str, 
        default='./data/gt/entailment_sputnik.csv',
        help="Path to the entailment verification ground truth."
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
        # Initialize models
        logger.info("Initializing models...")
        models = {
            "OpenAI GPT-4o": OpenAIGenerativeModel(
                api_key=args.api_key,
                model_name="gpt-4o"),
        }

        # Run evaluation
        logger.info("Starting entailment verification evaluation...")
        evaluate_entailment_verification(args.entailment_verification_path, models)
        logger.info("Entailment verification evaluation completed successfully")

    except Exception as e:
        logger.error(f"Error in main function: {e}")
        exit(1)


if __name__ == "__main__":
    main()
