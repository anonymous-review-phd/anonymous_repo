import json
import pandas as pd
from pandas import DataFrame
import concurrent.futures
from tqdm import tqdm

from src.generative_model.base_generative_model import AbstractGenerativeModel
from src.prompts.extracting_disinformation_narratives import extracting_disinformation_narratives


def generate_narrative(model: AbstractGenerativeModel, data: DataFrame, topic: str) -> tuple[dict, str]:
    # Get all documents corresponding to the specified topic.
    documents = data.loc[data["topic"] == topic, "document"].tolist()

    # Build the prompt for narrative generation.
    prompt = extracting_disinformation_narratives(documents)

    # Request a response from the generative model.
    model_output = model.get_response(prompt)

    try:
        narrative_content = json.loads(model_output)
    except json.JSONDecodeError:
        narrative_content = {"response": None}

    return narrative_content, topic


def extract_narratives(data: pd.DataFrame, model: AbstractGenerativeModel) -> dict:
    narratives = {}
    unique_topics = data["topic"].unique()

    # Use a thread pool to handle multiple topics concurrently.
    with concurrent.futures.ThreadPoolExecutor(max_workers=64) as executor:
        tasks = [executor.submit(generate_narrative, model, data, topic) for topic in unique_topics]
        for task in tqdm(concurrent.futures.as_completed(tasks), total=len(tasks)):
            narrative_result, topic_id = task.result()
            narratives[topic_id] = narrative_result.get("response")

    # Ensure topic keys are integers.
    return {int(key): value for key, value in narratives.items()}


def run_narrative_derivation(input_csv, output_csv, output_txt, gen_model: AbstractGenerativeModel):
    # Read the CSV containing clustered claims.
    claims_df = pd.read_csv(input_csv)

    # Extract narratives for each unique topic.
    narratives_dict = extract_narratives(claims_df, gen_model)

    # Map the derived narratives back to the DataFrame.
    claims_df["topic_description"] = claims_df["topic"].map(narratives_dict)
    claims_df.to_csv(output_csv, index=False)

    # Save the predicted narratives to a text file, excluding topics labeled as -1.
    with open(output_txt, "w") as file_out:
        file_out.write("\n".join([narrative for topic, narrative in narratives_dict.items() if topic != -1]))
