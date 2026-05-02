"""
Download Stack Overflow Developer Survey data.
Run this script once to get the dataset before analysis.
"""

import os
import zipfile
import urllib.request

# SO survey direct download URL (2023 survey - publicly available)
SURVEY_URL = "https://info.stackoverflowsolutions.com/rs/719-EMH-566/images/stack-overflow-developer-survey-2023.zip"
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))
ZIP_PATH = os.path.join(OUTPUT_DIR, "survey_2023.zip")

def download_survey():
    if os.path.exists(os.path.join(OUTPUT_DIR, "survey_results_public.csv")):
        print("✅ Dataset already exists. Skipping download.")
        return

    print("📥 Downloading Stack Overflow Developer Survey 2023...")
    print("   (~50MB, may take a minute...)")

    try:
        urllib.request.urlretrieve(SURVEY_URL, ZIP_PATH)
        print("✅ Download complete. Extracting...")
        with zipfile.ZipFile(ZIP_PATH, "r") as zf:
            zf.extractall(OUTPUT_DIR)
        os.remove(ZIP_PATH)
        print("✅ Dataset ready! File: data/survey_results_public.csv")
    except Exception as e:
        print(f"❌ Auto-download failed: {e}")
        print()
        print("👉 Manual download steps:")
        print("   1. Go to: https://survey.stackoverflow.co/")
        print("   2. Scroll to 'Download full data set'")
        print("   3. Extract the ZIP into the data/ folder")
        print("   4. Make sure survey_results_public.csv is in data/")

if __name__ == "__main__":
    download_survey()
