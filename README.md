This repository provides tools for extracting disinformation narratives from news articles leveraging databases with verified false claims.

## Installation

1. Ensure Python 3.9 or higher is installed on your machine.
2. Install CUDA 12.2 or higher if you're planning to run the code on a GPU:
   - Make sure the version of CUDA is compatible with your GPU driver and the version of PyTorch or other libraries you're using.

3. Clone this repository to your local machine:
   ```bash
   git clone <repository_url>
   ```
4. Navigate to the project directory:
   ```bash
   cd <project_directory>
   ```
5. Install the required Python libraries:
   ```bash
   pip install -r requirements.txt
   ```

## Usage
### 1. Data Preparation

#### 1.1 Install the Correct Version of ChromeDriver
- Ensure the ChromeDriver version matches your installed version of Chrome. Refer to the official [Google Chrome Testing Versions](https://googlechromelabs.github.io/chrome-for-testing/) page to download the correct version. (Check out the the [JSON API endpoints](https://googlechromelabs.github.io/chrome-for-testing/known-good-versions-with-downloads.json) to find a specific version.)
- Update the `DRIVER_PATH = "/path/to/chromedriver"` line in the code of script `scripts/prepare_dataset.py` with the path to your `chromedriver`.

#### 1.2 Execute the Script
- Run the script in your terminal to process all the news article datasets:
  ```bash
  python scripts/prepare_dataset.py
  ```
  This script will process the following datasets:
  - guardian-covid.csv
  - guardian-ukraine.csv
  - sputnik-covid.csv
  - sputnik-ukraine.csv
  - pravda-ukraine.csv
  - naturalnews-covid.csv
  - breitbart-migration.csv
  - sputnik-migration.csv
  - guardian-migration.csv

### 2. Identify False Segments  

This step involves extracting false segments from news articles by leveraging embedding models. The following command executes the extraction pipeline:  

```bash
python scripts/identify_false_segments.py --news_articles <path_to_articles> \
    --verified_false_segments <path_to_verified_disinfo> \
    --output_false_segments_candidate_path <path_to_candidate_segments>
```

#### Arguments:
- `--news_articles`: Path to the raw news articles dataset (default: `./data/raw/sputnik.csv`).
- `--verified_false_segments`: Path to the verified disinformation dataset (default: `./data/raw/euvsdisinfo.csv`).
- `--output_false_segments_candidate_path`: Path to store the extracted candidate false segments (default: `./data/processed/false_segments_candidate.csv`).

### 3. Verify False Segments through Entailment

This step verifies the candidate false segments through entailment verification using a generative AI model. The following command executes the verification process:

```bash
python scripts/entailment_verification.py --output_false_segments_candidate_path <path_to_candidate_segments> \
    --output_false_segments_path <path_to_verified_segments> \
    --api_key <your_openai_api_key>
```

#### Arguments:
- `--output_false_segments_candidate_path`: Path to the candidate false segments (default: `./data/processed/false_segments_candidate.csv`).
- `--output_false_segments_path`: Path to store the verified false segments (default: `./data/processed/false_segments.csv`).
- `--api_key`: API key for OpenAI's generative model (required).

### 4. Cluster False Segments  

This step involves clustering false segments by using embedding models for representation and clustering algorithms for grouping similar segments. The following command executes the entire clustering pipeline:  

```bash
python scripts/cluster_false_segments.py --input_data <path_to_false_segments> \
    --output_data <path_to_clustered_segments> \
    --umap_parameters "{'n_components': 256, 'n_neighbors': 15}" \
    --hdbscan_parameters "{'min_cluster_size': 20, 'min_samples': 35}"
```

#### Arguments:
- `--input_data`: Path to the processed false segments dataset (default: `./data/processed/false_segments.csv`).
- `--output_data`: Path to store the clustered segments (default: `./data/processed/clustered_segments.csv`).
- `--umap_parameters`: Dictionary defining UMAP dimensionality reduction parameters (default: `{"n_components": 256, "n_neighbors": 15}`).
- `--hdbscan_parameters`: Dictionary defining HDBSCAN clustering parameters (default: `{"min_cluster_size": 20, "min_samples": 35}`).

### 5. Derive Disinformation Narratives  

This step extracts disinformation narratives from the clustered segments dataset using generative AI. The following command executes the narrative derivation process:  

```bash
python scripts/extracting_disinformation_narratives.py --clustered_file <path_to_clustered_segments> \
    --narrative_csv <path_to_narrative_csv> \
    --narrative_text <path_to_narrative_text> \
    --api_key <your_openai_api_key>
```

#### Arguments:
- `--clustered_file`: Path to the CSV file containing clustered segments (default: `./data/processed/clustered_segments.csv`).
- `--narrative_csv`: Path to save the derived disinformation narratives in CSV format (default: `./data/processed/predicted_narratives_ds.csv`).
- `--narrative_text`: Path to save the predicted narratives in a text file (default: `./data/processed/predicted_narratives.txt`).
- `--api_key`: API key for OpenAI generative model (required, uses gpt-4o by default).

## Testing

The repository includes test scripts in the `tests` directory to evaluate the different components of the pipeline. Below are the available tests:

- `test_matching_false_segments.py`: Tests the extraction of false segments from news articles.
- `test_entailment.py`: Tests the entailment verification of claims.
- `test_clustering.py`: Tests the clustering of false segments.
- `test_narratives.py`: Tests the derivation of disinformation narratives.

### Example: Testing Extract False Segments  

This step processes fact-checking articles to extract false segments for evaluation. The following command executes the extraction pipeline:  

```bash
python tests/test_matching_false_segments.py --ground_truth_fact_checking_articles_path <path_to_fact_checking_articles> \
    --verified_false_claims <path_to_verified_disinfo> \
    --output_false_segments_candidate_path <path_to_candidate_segments>
```

#### Arguments:
- `--ground_truth_fact_checking_articles_path`: Path to the raw fact-checking articles dataset (default: `./data/gt/testing_news_articles.csv`).
- `--verified_false_claims`: Path to the raw verified disinformation database (default: `./data/raw/euvsdisinfo.csv`).
- `--output_false_segments_candidate_path`: Path to store the extracted candidate false segments (default: `./data/processed/false_segments_candidate_test.csv`).

### Example: Testing Evaluate Entailment Verification  

This step evaluates entailment verification using a generative AI model and computes performance metrics. The following command executes the evaluation process:  

```bash
python tests/test_entailment.py --api_key <your_openai_api_key> \
    --entailment_verification_path <path_to_ground_truth>
```

#### Arguments:
- `--api_key`: API key for generative model (required) (OpenAI).
- `--entailment_verification_path`: Path to the entailment verification ground truth dataset (default: `./data/gt/entailment_sputnik.csv`).

### Example: Testing Clustering Pipeline for False Segments  

This step clusters false segments using embedding models and dimensionality reduction techniques. The following command executes the clustering pipeline:  

```bash
python tests/test_clustering.py --disinformation_chunks <path_to_false_segments> \
    --embedding_paths <path_to_embeddings> \
    --embedding_model_name <embedding_model> \
    --clustering_output_file <path_to_clustering_results> 
```

#### Arguments:
- `--disinformation_chunks`: Path to the false segments dataset (default: `./data/processed/disinformation_chunks.csv`).
- `--embedding_paths`: Path to embeddings (default: `./data/embeddings/embeddings.pt`).
- `--embedding_model_name`: Name of the embedding model to use (default: `Salesforce/SFR-Embedding-2_R`).
- `--clustering_output_file`: Path to store clustering results (default: `./data/results/clustering_results.txt`).

### Example: Testing Narrative Derivation

This step evaluates predicted disinformation narratives against ground truth using Weighted Chamfer Distance. The following command executes the evaluation process:  

```bash
python tests/test_narratives.py --predicted_narratives_path <path_to_predicted_narratives> \
    --ground_truth_narratives_path <path_to_ground_truth_narratives>
```

#### Arguments:
- `--predicted_narratives_path`: Path to the predicted narratives text file (default: `./data/processed/predicted_narratives.txt`).
- `--ground_truth_narratives_path`: Path to the ground truth narratives text file (default: `./data/gt/ground_truth_narratives.txt`).

# Dataset

## Data Directory Structure
The `data/` directory contains the following files:

1. **raw/sputnik-ukraine.csv**  
   - Dataset containing news articles related to Ukraine from SputnikGlobal.
2. **raw/sputnik-covid.csv**  
   - Dataset containing news articles related to COVID-19 from SputnikGlobal.
2. **raw/sputnik-migration.csv**  
   - Dataset containing news articles related to Migration from SputnikGlobal.
3. **raw/pravda-ukraine.csv**  
   - Dataset containing news articles related to Ukraine from News-Pravda.
4. **raw/guardian-ukraine.csv**  
   - Dataset containing news articles related to Ukraine from The Guardian.
5. **raw/guardian-covid.csv**  
   - Dataset containing news articles related to COVID-19 from The Guardian.
5. **raw/guardian-migration.csv**  
   - Dataset containing news articles related to Migration from The Guardian.
6. **raw/naturalnews-covid.csv**  
   - Dataset containing news articles related to COVID-19 from Natural News.
6. **raw/breitbart-migration.csv**  
   - Dataset containing news articles related to Migration from Breitbart.
7. **raw/euvsdisinfo.csv**  
   - Dataset containing verified disinformation from the EUvsDisinfo database.
8. **raw/gfce-ukraine.csv**  
   - Additional dataset containing information from GFCE related to Ukraine.
9. **raw/gfce-migration.csv**  
   - Additional dataset containing information from GFCE related to Migration.
10. **gt/testing_news_articles.csv**  
    - Ground truth dataset for testing the extraction of false segments.
11. **gt/entailment_sputnik.csv**  
    - Ground truth dataset for testing entailment verification.
12. **gt/ground_truth_narratives.txt**
    - Ground truth narratives for testing narrative derivation.

## Predicted Narratives and Annotation
The repository also includes annotated predicted narratives for different news sources and topics in the `predicted_narratives_and_annotation/` directory:
- GUARDIAN_UKRAINE_PRED_NARR_ANNOT.csv
- GUARDIAN_COVID-19_PRED_NARR_ANNOT.csv
- NATURALNEWS_COVID-19_PRED_NARR_ANNOT.csv
- PRAVDA_UKRAINE_PRED_NARR_ANNOT.csv
- SPUTNIK_COVID-19_PRED_NARR_ANNOT.csv
- SPUTNIK_UKRAINE_PRED_NARR_ANNOT.csv
- SPUTNIK_MIGRATION_PRED_NARR_ANNOT.csv
- GUARDIAN_MIGRATION_PRED_NARR_ANNOT.csv
- BREITBART_MIGRATION_PRED_NARR_ANNOT.csv
