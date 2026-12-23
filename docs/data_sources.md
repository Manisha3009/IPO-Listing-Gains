# Data sources

`config/data_sources.yaml` lists every external file with repository, commit, licence and purpose. `config/data_sources.lock.json` holds the SHA-256 checksums. `python scripts/prepare_data.py` downloads, verifies and merges the files.

## Sources used for training

| Source | Content | Licence situation |
|---|---|---|
| `Harshit-2118/IPO-Analysis`, master file | 747 offers from 2006 to 2025: price, size, subscription, listing open and close | No licence stated. Original provider not confirmed upstream |
| `Harshit-2118/IPO-Analysis`, reviewed 2026 files | 98 IPOs built upstream from NSE allotment notices and bhavcopies, with source links | No licence stated |
| `nils44344/india-ipo-gmp-accuracy` (PaisaTools) | GMP captured live before listing | CC BY 4.0 |
| `Spectrumz00/india-ipo-gmp-data` (gmptoday.in) | Final GMP before listing | CC BY 4.0 |
| `abhnxvj/ipo-listing-gain-predictor` | GMP percentage, third choice, only for rows that pass a trust test | No licence stated |
| `GrivaRadadiya/indian_ipo_market_analysis` | NSE past-issues register: symbol and closing date | No licence stated |
| `aswinv90/indian-market-historical-data` | Nifty 50 and Sensex daily closes | Non-commercial research and personal use, with attribution |

Audit only: `AgentAhmed/Predicting-Listing-Gains-in-the-Indian-IPO-Market` (a mirror of the Moneycontrol file).

Data credits: PaisaTools (https://paisatools.co.in/ipo/gmp-accuracy), gmptoday.in, Aswin V.

## Why the files are not in this repository

"No licence stated" means that the authors have not given permission to redistribute. The original files are therefore ignored by Git and downloaded when needed. Use the project for learning and as a portfolio piece. **Get permission or a licensed data feed before any commercial use.**

One exception: the live site needs its records at hand, so `frontend/lib/server/data/ipos.json` contains the facts that the public pages display (company, dates, prices, subscription, GMP). These are published facts from exchanges and trackers, merged and corrected by this project. If a source owner objects, or if you prefer a repository without them, make the repository private. Vercel can deploy private repositories too.

## How the dataset is built

1. Join the 2006 to 2025 file with the reviewed 2026 records.
2. Remove 3 exact duplicates, 17 follow-on offers, 13 REITs and InvITs, 1 depository receipt, 6 records with impossible dates and 2 without a listing price.
3. Add symbol and closing date from the NSE register. For older issues the closing date is estimated as two business days after opening and marked with `close_date_estimated` (43% of rows).
4. Add the GMP. A tracker row is accepted only if its issue price matches within one rupee. The third source must also match the issue size within 5%.
5. Add index momentum and sentiment, using only closes on or before the prediction date.
6. Validate the result and recompute every gain.

`datasets/processed/build_report.json` records the counts of each step.

## Definitions

- **Listing gain:** opening price on listing day against the issue price, in percent.
- **QIB subscription:** includes the anchor portion, as in NSE totals. Most IPO websites leave anchors out. The form converts the published figure: `0.4 × published + 0.6`, which assumes the usual 60% anchor share.
- **Market sentiment:** bullish if the index rose more than 2% in 30 days and stands above its 50-day average, bearish for the opposite, otherwise neutral.
- **Sector:** assigned by hand from the company business in `config/sector_labels.csv`. It is a curated label and not an official classification, so correct any label you disagree with.

## If a source disappears

- Keep a private backup of `datasets/raw/`. `python scripts/prepare_data.py --offline` works from it.
- Or load the data into your PostgreSQL database once with `python scripts/seed_database.py`. The API then reads the history from there.
- If an upstream file changes, the checksum test stops the build. Review the change before you accept it with `--update-lock`.
