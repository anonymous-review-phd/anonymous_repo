#!/usr/bin/env python3

import argparse
import json
import os
import glob
import pandas as pd
import logging
from typing import List, Dict, Tuple, Optional, Union, Any

from src.generative_model.openai_generative_model import OpenAIGenerativeModel
from src.prompts.test_narratives_prompts import (
    find_closest_sentence_prompt,
    assess_thematic_alignment_prompt,
    assess_stance_alignment_prompt
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def find_closest_sentence(sentences: List[str], target_sentence: str, gen_model: Any) -> str:
    system_prompt, user_prompt = find_closest_sentence_prompt(sentences, target_sentence)

    try:
        return gen_model.get_response(user_prompt, system_prompt)
    except Exception as e:
        logger.error(f"Error finding closest sentence: {e}")
        return f"[Error]: {e}"


def assess_thematic_alignment(sentence1: str, sentence2: str, gen_model: Any) -> Tuple[Optional[int], str]:
    system_prompt, user_prompt = assess_thematic_alignment_prompt(sentence1, sentence2)

    try:
        content = gen_model.get_response(user_prompt, system_prompt)
        json_content = json.loads(content)
        return json_content['score'], json_content['explanation']
    except Exception as e:
        logger.error(f"Error assessing thematic alignment: {e}")
        return None, f"[Error]: {e}"


def assess_stance_alignment(sentence1: str, sentence2: str, gen_model: Any) -> Tuple[Optional[int], str]:
    system_prompt, user_prompt = assess_stance_alignment_prompt(sentence1, sentence2)

    try:
        content = gen_model.get_response(user_prompt, system_prompt)
        json_content = json.loads(content)
        return json_content["score"], json_content["explanation"]
    except Exception as e:
        logger.error(f"Error assessing stance alignment: {e}")
        return None, f"[Error]: {e}"


def load_dino_predicted_narratives() -> Dict[str, List[str]]:
    narratives_by_dataset = {}
    csv_files = glob.glob("predicted_narratives_and_annotation/*.csv")

    if not csv_files:
        logger.warning("No CSV files found in predicted_narratives_and_annotation directory")
        return narratives_by_dataset

    logger.info(f"Found {len(csv_files)} CSV files in predicted_narratives_and_annotation directory")

    for file_path in csv_files:
        try:
            dataset_name = os.path.basename(file_path).replace(".csv", "")
            df = pd.read_csv(file_path)
            if "DiNO_predicted_narrative" in df.columns:
                file_narratives = df["DiNO_predicted_narrative"].dropna().tolist()
                logger.info(f"Loaded {len(file_narratives)} narratives from {dataset_name}")
                narratives_by_dataset[dataset_name] = file_narratives
            else:
                logger.warning(f"File {file_path} does not contain DiNO_predicted_narrative column")
        except Exception as e:
            logger.error(f"Error loading narratives from {file_path}: {e}")

    total_narratives = sum(len(narratives) for narratives in narratives_by_dataset.values())
    logger.info(
        f"Loaded a total of {total_narratives} DiNO predicted narratives from {len(narratives_by_dataset)} datasets")
    return narratives_by_dataset


def run_narrative_evaluation(
        predicted_narratives_path: str,
        ground_truth_narratives_path: str,
        gen_model: Any,
        use_dino_narratives: bool = True
) -> None:
    # Load ground truth narratives
    logger.info(f"Loading ground truth narratives from {ground_truth_narratives_path}")
    with open(ground_truth_narratives_path, "r", encoding="utf-8") as f:
        ground_truth = [l.strip() for l in f if l.strip()]

    # Create output directory
    os.makedirs("./data/eval", exist_ok=True)
    out_path = "./data/eval/llm_judge_results.jsonl"

    # Load predicted narratives
    if use_dino_narratives:
        logger.info("Using DiNO predicted narratives from CSV files")
        narratives_by_dataset = load_dino_predicted_narratives()
        if not narratives_by_dataset:
            logger.error(
                "No DiNO predicted narratives found. Please check the CSV files in the predicted_narratives_and_annotation directory.")
            return

        # Process each dataset separately
        dataset_scores = {}
        total_thematic_scores, total_stance_scores = [], []

        with open(out_path, "w", encoding="utf-8") as out_f:
            for dataset_name, predicted_narratives in narratives_by_dataset.items():
                logger.info(f"Processing dataset: {dataset_name} with {len(predicted_narratives)} narratives")

                thematic_scores, stance_scores = [], []

                for i, pred in enumerate(predicted_narratives):
                    logger.info(f"Evaluating narrative {i + 1}/{len(predicted_narratives)} from {dataset_name}")

                    closest = find_closest_sentence(ground_truth, pred, gen_model)
                    try:
                        closest_txt = json.loads(closest)["response"]
                        thematic_score, thematic_expl = assess_thematic_alignment(pred, closest_txt, gen_model)
                        stance_score, stance_expl = assess_stance_alignment(pred, closest_txt, gen_model)

                        logger.info(
                            f"Narrative {i + 1} from {dataset_name} - Stance score: {stance_score}, Thematic score: {thematic_score}")

                        record = {
                            "dataset": dataset_name,
                            "target_narrative": pred,
                            "matched_ground_truth": closest_txt,
                            "thematic_alignment_score": thematic_score,
                            "thematic_explanation": thematic_expl,
                            "stance_alignment_score": stance_score,
                            "stance_explanation": stance_expl
                        }
                        out_f.write(json.dumps(record, ensure_ascii=False) + "\n")

                        if isinstance(thematic_score, int):
                            thematic_scores.append(thematic_score)
                            total_thematic_scores.append(thematic_score)
                        if isinstance(stance_score, int):
                            stance_scores.append(stance_score)
                            total_stance_scores.append(stance_score)
                    except Exception as e:
                        logger.error(f"Error processing narrative {i + 1} from {dataset_name}: {e}")
                        record = {
                            "dataset": dataset_name,
                            "target_narrative": pred,
                            "error": str(e)
                        }
                        out_f.write(json.dumps(record, ensure_ascii=False) + "\n")

                # Calculate average scores for this dataset
                if thematic_scores:
                    avg_thematic = sum(thematic_scores) / len(thematic_scores)
                    dataset_scores[dataset_name] = {
                        "thematic": avg_thematic,
                        "stance": sum(stance_scores) / len(stance_scores) if stance_scores else 0,
                        "count": len(predicted_narratives)
                    }

            # Display scores for each dataset in a row
            logger.info("\n" + "=" * 80)
            logger.info("Dataset Scores:")
            logger.info("-" * 80)
            logger.info(f"{'Dataset':<30} | {'Narratives':<10} | {'Thematic Score':<15} | {'Stance Score':<15}")
            logger.info("-" * 80)

            for dataset_name, scores in dataset_scores.items():
                logger.info(
                    f"{dataset_name:<30} | {scores['count']:<10} | {scores['thematic']:.2f}{' ' * 11} | {scores['stance']:.2f}")

            logger.info("=" * 80)
    else:
        # Check if the predicted narratives file exists
        if not os.path.exists(predicted_narratives_path):
            raise FileNotFoundError(
                f"Dataset not found at '{predicted_narratives_path}'.\n"
                "Ensure the following scripts have been executed in order:\n"
                "1. scripts/identify_false_segments.py\n"
                "2. scripts/entailment_verification.py\n"
                "3. scripts/cluster_false_segments.py\n"
                "4. scripts/extracting_disinformation_narratives.py\n"
                "Refer to the README for detailed instructions."
            )

        logger.info(f"Loading predicted narratives from {predicted_narratives_path}")
        with open(predicted_narratives_path, "r", encoding="utf-8") as f:
            predicted = [l.strip() for l in f if l.strip()]

        logger.info(f"Found {len(ground_truth)} ground truth narratives and {len(predicted)} predicted narratives")

        thematic_scores, stance_scores = [], []

        logger.info("Starting narrative evaluation...")
        with open(out_path, "w", encoding="utf-8") as out_f:
            for i, pred in enumerate(predicted):
                logger.info(f"Evaluating narrative {i + 1}/{len(predicted)} from {predicted_narratives_path}")

                closest = find_closest_sentence(ground_truth, pred, gen_model)
                try:
                    closest_txt = json.loads(closest)["response"]
                    thematic_score, thematic_expl = assess_thematic_alignment(pred, closest_txt, gen_model)
                    stance_score, stance_expl = assess_stance_alignment(pred, closest_txt, gen_model)

                    logger.info(f"Narrative {i + 1} - Stance score: {stance_score}, Thematic score: {thematic_score}")

                    record = {
                        "target_narrative": pred,
                        "matched_ground_truth": closest_txt,
                        "thematic_alignment_score": thematic_score,
                        "thematic_explanation": thematic_expl,
                        "stance_alignment_score": stance_score,
                        "stance_explanation": stance_expl
                    }
                    out_f.write(json.dumps(record, ensure_ascii=False) + "\n")

                    if isinstance(thematic_score, int):
                        thematic_scores.append(thematic_score)
                    if isinstance(stance_score, int):
                        stance_scores.append(stance_score)
                except Exception as e:
                    logger.error(f"Error processing narrative {i + 1}: {e}")
                    record = {
                        "target_narrative": pred,
                        "error": str(e)
                    }
                    out_f.write(json.dumps(record, ensure_ascii=False) + "\n")

        if thematic_scores:
            avg_thematic = sum(thematic_scores) / len(thematic_scores)
            logger.info(f"✔ Average Thematic Alignment Score: {avg_thematic:.2f}")
        else:
            logger.warning("No valid thematic scores were collected")

        if stance_scores:
            avg_stance = sum(stance_scores) / len(stance_scores)
            logger.info(f"✔ Average Stance/Intent Alignment Score: {avg_stance:.2f}")
        else:
            logger.warning("No valid stance scores were collected")

    logger.info(f"✔ Saved detailed results to: {out_path}")


def main():
    """Main function to run the narrative evaluation."""
    parser = argparse.ArgumentParser(
        description="Evaluate predicted narratives against ground truth using an LLM judge."
    )
    parser.add_argument(
        "--predicted_narratives_path",
        type=str,
        default='./data/processed/predicted_narratives.txt',
        help="Path to the predicted narratives text file."
    )
    parser.add_argument(
        "--ground_truth_narratives_path",
        type=str,
        default='./data/gt/ground_truth_narratives.txt',
        help="Path to the ground truth narratives text file."
    )
    parser.add_argument(
        "--api_key",
        type=str,
        help="API key for the OpenAI generative model.",
        required=False
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="gpt-4.1",
        help="Name of the OpenAI model to use (default: gpt-4.1)"
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging"
    )
    parser.add_argument(
        "--use_dino_narratives",
        action="store_true",
        help="Use DiNO predicted narratives from CSV files in the predicted_narratives_and_annotation directory",
        default=True
    )

    args = parser.parse_args()

    # Set logging level based on verbose flag
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
        logger.debug("Verbose logging enabled")

    logger.info(f"Initializing OpenAI model: {args.model_name}")
    gen_model = OpenAIGenerativeModel(args.api_key, model_name=args.model_name)

    run_narrative_evaluation(
        predicted_narratives_path=args.predicted_narratives_path,
        ground_truth_narratives_path=args.ground_truth_narratives_path,
        gen_model=gen_model,
        use_dino_narratives=args.use_dino_narratives
    )


if __name__ == "__main__":
    main()
