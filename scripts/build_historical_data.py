"""Build full Mark Six history from nfd.com.tw (1976 to current year)."""

import argparse
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
DATA_PATH = DATA_DIR / "data.json"
BASE_URL = "http://www.nfd.com.tw/house/year/{year}.htm"


def scrape_year(year):
    response = requests.get(BASE_URL.format(year=year), timeout=30)
    response.encoding = "big5"
    soup = BeautifulSoup(response.content, "html.parser")
    table = soup.find("table")

    if not table:
        raise ValueError(f"No table found for year {year}")

    rows = []
    for row in table.find_all("tr"):
        cells = row.find_all("td")
        rows.append([cell.text.strip() for cell in cells])

    return pd.DataFrame(rows[1:], columns=rows[0])


def build_historical_data(start_year=1976, end_year=None, save_year_csv=False):
    end_year = end_year or pd.Timestamp.now().year
    all_df = pd.DataFrame()

    for year in range(start_year, end_year + 1):
        print(f"Scraping {year}...")
        year_df = scrape_year(year)

        if save_year_csv:
            DATA_DIR.mkdir(parents=True, exist_ok=True)
            year_df.to_csv(DATA_DIR / f"{year}.csv")

        all_df = pd.concat([all_df, year_df], ignore_index=True)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    all_df.to_json(DATA_PATH)
    print(f"Saved {len(all_df)} rows to {DATA_PATH}")
    return all_df


def main():
    parser = argparse.ArgumentParser(description="Build full Mark Six historical data.")
    parser.add_argument("--start-year", type=int, default=1976)
    parser.add_argument("--end-year", type=int, default=None)
    parser.add_argument(
        "--save-year-csv",
        action="store_true",
        help="Also save each year as data/{year}.csv",
    )
    args = parser.parse_args()
    build_historical_data(
        start_year=args.start_year,
        end_year=args.end_year,
        save_year_csv=args.save_year_csv,
    )


if __name__ == "__main__":
    main()
