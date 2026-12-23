# Data audit

Reproduce with:

```bash
python scripts/prepare_data.py --audit
python scripts/audit_sources.py
```

The full output is in [data_audit.json](data_audit.json).

## 1. The popular Moneycontrol file has wrong labels

Many IPO tutorials use a file with 319 IPOs from 2010 to 2022 and the column `Listing_Gains_Percent`. 243 of its rows could be matched by name, date and issue price to records with exchange closing prices.

- **41 rows (17%) are wrong by more than 5 percentage points.**
- 28 rows are wrong by more than 30 points.

| Company | File says | Exchange close says |
|---|---:|---:|
| Salasar Techno Engineering | -74.8% | +143.1% |
| Fineotex Chemical | -79.9% | +101.3% |
| Jubilant Foodworks | -84.2% | +58.0% |
| Dixon Technologies | -67.2% | +63.7% |

**Likely cause:** the listing price was adjusted for later stock splits and bonus issues, while the issue price was not. Jubilant was issued at ₹145 and closed its first day at about ₹229. Dividing that close by 10, as a later split and bonus would do, gives ₹22.9. 22.9 / 145 - 1 = -84.2%, exactly the value in the file.

**Consequence:** a model trained on this file learns that some of the best IPOs were disasters. The file is used here for this audit only.

## 2. One GMP source was only partly usable

A mirror of ipogyani.com offers GMP, P/E and debt ratios for 312 IPOs. Checks against the exchange data showed:

- **2022 is scrambled.** Only 8% of its issue sizes match. From 2023 on, 95% or more match.
- **2024 GMP in rupees is misaligned.** 77 of 89 rows contradict the percentage column next to them. The percentages agree with independent trackers, the rupee values do not.
- **P/E is not credible.** Swiggy and Delhivery were loss-making at their IPOs, yet the file gives them P/E ratios of 34 and 33.

**Consequence:** P/E, debt-to-equity and the issue split from this source are rejected. Its GMP percentage is used only if two better sources have no value and the row passes the trust test. That applies to 88 of the 296 GMP values.

## 3. Independent check of the listing prices

178 opening prices were compared with the gmptoday.in tracker. 91% agree within 2%. Remaining differences can come from the exchange used (NSE or BSE) or from errors on either side.

## What is still uncertain

- The original provider of the 2006 to 2025 file is not confirmed.
- Historical GMP values have a date but no provable time of day.
- Sector labels are curated by hand.
