import requests
import pandas as pd
import trafilatura
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.chrome.options import Options
from tqdm import tqdm
import logging
from typing import List, Dict, Optional

# Set up logging details
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

# Update the path to your ChromeDriver binary
DRIVER_PATH = "/path/to/chromedriver"


def retrieve_page_text(page_url: str) -> Optional[str]:

    try:
        # Define headers to mimic a common web browser
        custom_headers = {
            'User-Agent': (
                'Mozilla/5.0 (Windows NT 10.0; Win64; x64) '
                'AppleWebKit/537.36 (KHTML, like Gecko) '
                'Chrome/91.0.4472.124 Safari/537.36'
            )
        }
        # Try fetching via requests first
        http_response = requests.get(page_url, headers=custom_headers, timeout=15, allow_redirects=True)
        if http_response.status_code == 200:
            raw_data = http_response.content
        else:
            logging.warning(f"Standard request failed for {page_url}; switching to Selenium.")
            # Configure Selenium options for headless browsing
            options = Options()
            options.add_argument("--headless")
            options.add_argument("--no-sandbox")
            options.add_argument("--disable-dev-shm-usage")
            options.add_argument(f"user-agent={custom_headers['User-Agent']}")

            # Initialize Selenium ChromeDriver
            service = Service(DRIVER_PATH)
            browser = webdriver.Chrome(service=service, options=options)
            browser.get(page_url)

            try:
                # Wait until the page body is present
                WebDriverWait(browser, 10).until(
                    EC.presence_of_element_located((By.XPATH, "//body"))
                )
                page_html = browser.page_source
                raw_data = page_html.encode('utf-8')
            finally:
                browser.quit()

        # Use trafilatura to extract the main text from the raw HTML/data
        extracted = trafilatura.bare_extraction(raw_data, with_metadata=False)
        return extracted.raw_text if extracted and extracted.raw_text else None

    except Exception as error:
        logging.error(f"Error retrieving content from {page_url}: {error}")
        return None


def process_page_list(url_list: List[str]) -> Dict[str, Optional[str]]:

    results = {}
    for link in tqdm(url_list, desc="Fetching page content"):
        text_content = retrieve_page_text(link)
        results[link] = text_content
    return results


def update_csv_with_content(file_location: str) -> None:

    try:
        data_frame = pd.read_csv(file_location)

        if 'url' not in data_frame.columns:
            logging.error(f"The CSV file at {file_location} does not contain a 'url' column.")
            return

        url_entries = data_frame['url'].dropna().tolist()
        logging.info(f"Found {len(url_entries)} URLs in {file_location}.")

        # Retrieve text content for each URL
        page_texts = process_page_list(url_entries)

        # Map the retrieved content to a new column
        data_frame['content_dec'] = data_frame['url'].map(page_texts)
        data_frame.to_csv(file_location, index=False)
        logging.info(f"File successfully updated and saved: {file_location}")

    except Exception as ex:
        logging.error(f"Error while processing {file_location}: {ex}")


def main():
    # List of CSV files to update with extracted webpage content
    csv_files = [
        "./data/raw/guardian-covid.csv",
        "./data/raw/guardian-ukraine.csv",
        "./data/raw/sputnik-covid.csv",
        "./data/raw/sputnik-ukraine.csv",
        "./data/raw/pravda-ukraine.csv",
        "./data/raw/naturalnews-covid.csv"
    ]

    for csv_file in csv_files:
        update_csv_with_content(csv_file)


if __name__ == "__main__":
    main()
