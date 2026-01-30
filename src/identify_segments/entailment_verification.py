import json

import pandas as pd

from src.generative_model.base_generative_model import AbstractGenerativeModel
import concurrent.futures
from tqdm import tqdm

from src.prompts.entailment_verification import entailment_verification


def extract_narrative(client: AbstractGenerativeModel, article: str, false_claim: str, prompt_template) -> dict:

    client_response = client.get_response(prompt_template(article, false_claim))

    try:
        extracted_narratives = json.loads(client_response)
    except json.JSONDecodeError:
        extracted_narratives = {"result": None}
    return extracted_narratives


def process_entailment_verification(df: pd.DataFrame, llm: AbstractGenerativeModel, prompt_template) -> pd.DataFrame:

    results = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=24) as executor:
        futures = {executor.submit(extract_narrative, llm, row["Article"], row["FalseClaim"], prompt_template): index for index, row in df.iterrows()}
        for future in tqdm(concurrent.futures.as_completed(futures), total=len(futures), desc="Entailment Verification"):
            try:
                index = futures[future]
                result = future.result()
                results[index] = result["result"] if result["result"] is not None else None
            except Exception as exc:
                print(f"Error processing row: {exc}")
                results[index] = None
    df["predicted_entailment"] = df.index.map(results)
    return df

def handle_entailment_verification(input_path, output_path, llm):
    df = pd.read_csv(input_path)
    df = process_entailment_verification(df, llm, entailment_verification)
    df.to_csv(output_path, index=False)