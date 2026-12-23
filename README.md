# IPO Listing Gains Prediction using PyTorch

A full-stack machine learning project that forecasts how an Indian IPO will open on listing day. A PyTorch multi-task network predicts the listing gain in percent, a performance category and a calibrated range. A Next.js dashboard explains it. The live site runs completely on Vercel. A FastAPI backend with PostgreSQL offers the same API for local use or a separate server.

![Overview page](docs/screenshots/overview.png)

**Live demo:** add your Vercel link here after deployment

> Educational project. It is not investment advice.

## Results at a glance

Tested once on 98 IPOs that opened in 2026. Training used 2006 to 2024 and validation used 2025.

| Forecast made | MAE | RMSE | R² | Right category | 80% range held |
|---|---:|---:|---:|---:|---:|
| After subscription closes | 9.77 points | 15.02 | 0.60 | 56% | 81% |
| Before subscription opens | 16.67 points | 23.52 | 0.02 | 22% | 81% |

Compared on the same test IPOs, after subscription closes:

| Method | MAE | R² |
|---|---:|---:|
| Grey market premium used directly | **9.62** | **0.64** |
| **PyTorch network** | 9.77 | 0.60 |
| Ridge regression | 11.62 | 0.51 |
| Random forest | 11.65 | 0.45 |
| Always the training median | 16.30 | -0.08 |

What this means:

- The network clearly beats ridge regression, a random forest and the historical median.
- It does **not** beat the grey market premium (GMP) used directly. With only 142 training IPOs that have a verified GMP, there is little left to learn beyond it.
- Before subscription opens, public information carries almost no signal. The app says so next to every such forecast.

## Business problem

Retail investors decide within days whether to apply for an IPO. They see many numbers (GMP, subscription multiples, issue size) but not how reliable each one is. This project turns them into one estimate with an honest error range, and shows where that estimate comes from.

## Objectives

1. Collect real Indian IPO data from accessible sources and check it before use.
2. Separate two prediction moments so that no later information leaks in.
3. Train and evaluate a PyTorch model against simple baselines.
4. Serve it through a tested API and a clear dashboard.

## Architecture

```mermaid
flowchart LR
    subgraph Offline
        A[Pinned source files] --> B[Ingestion and trust tests]
        B --> C[Validation and cleaning]
        C --> D[Leak-safe features]
        D --> E[PyTorch ensemble]
        E --> F[Evaluation and calibration]
        F --> G[(Versioned artifacts)]
    end
    G -->|exported weights| K
    subgraph Vercel [Live site on Vercel]
        J[Next.js dashboard] <--> K[Built-in API]
    end
    subgraph Server [Local or own server]
        G --> H[FastAPI and PyTorch]
        H <--> I[(PostgreSQL)]
    end
    J <-.->|optional| H
    U((User)) --> J
```

More detail: [docs/architecture.md](docs/architecture.md)

## Technology

| Part | Tools |
|---|---|
| Data | Pandas, NumPy, PyArrow, openpyxl |
| Model | PyTorch, Scikit-learn (imputation and scaling statistics, baselines) |
| API | Next.js route handlers on Vercel. FastAPI, Pydantic and Uvicorn for local or own servers |
| Database | PostgreSQL in production, SQLite locally, SQLAlchemy 2 |
| Dashboard | Next.js, React, TypeScript, Plotly |
| Quality | Pytest, Ruff, ESLint, GitHub Actions, Docker |

## Dataset

806 real mainboard IPOs listed from September 2006 to December 2026.

- The original third-party files are **downloaded by a script and not stored in this repository**. Every file is pinned to a commit and checked with SHA-256.
- The records that the public pages display are stored in `frontend/lib/server/data/ipos.json`. Read [docs/data_sources.md](docs/data_sources.md) before you reuse them.
- Follow-on offers, REITs, InvITs and records with impossible dates are removed by documented rules.
- Verified GMP exists for 296 IPOs, all listed since 2023.
- P/E, debt-to-equity, revenue growth and profit growth are **empty**, because no trustworthy source was found. The schema, form and code support them. They become model inputs automatically once training data contains at least 60 values.
- `datasets/sample/ipo_sample_synthetic.csv` holds 240 **synthetic** records with all columns filled. Every row is marked `is_synthetic`. It is for tests and demonstrations only.

A finding worth reading: in a widely copied Moneycontrol file, 41 of 243 checkable listing gains are wrong by more than 5 points. See [docs/data_audit.md](docs/data_audit.md) and [docs/data_sources.md](docs/data_sources.md).

## Preprocessing

`src/data/validation.py` converts types, removes duplicates, blanks impossible values, flags outliers and recomputes every gain from its prices. `src/data/preprocessing.py` caps extremes, fills missing values with medians, adds missing-value flags, scales numbers and one-hot encodes the sector.

All statistics are learned from training rows only. They are saved as JSON, so the API applies exactly the same steps without unpickling a file.

## Feature engineering

Every feature has a name, formula, meaning and list of allowed moments in `src/features/feature_engineering.py`. The dashboard page "How it works" shows the same list.

| Group | Examples | Before opening | After closing |
|---|---|:---:|:---:|
| Issue terms | log issue price, log issue size | yes | yes |
| Market | index change over 30 days, sentiment score, recent IPO gains | yes | yes |
| Sector | sector, recent gains in the sector | yes | yes |
| Demand | QIB, NII, retail and combined demand scores | | yes |
| Grey market | GMP as a share of the issue price, GMP available | | yes |

The listing price and the listing gain are targets only. Tests check that changing an outcome never changes that row's features.

## Model

```
features ──> [Linear 32, BatchNorm, ReLU, Dropout] ──> [Linear 16, BatchNorm, ReLU, Dropout]
                                                              │
                              ┌───────────────────────────────┴──────────────┐
                       regression head                                 category head
                  gain = GMP anchor + correction            learned spread -> 4 ordered categories
```

- **Anchor:** the network starts from the GMP and learns a correction. Without a GMP it starts from the level that subscription demand implies.
- **Two outputs:** Huber loss for the gain, cross-entropy for the category.
- **Ensemble:** five networks from different seeds are averaged. Each has 1,650 parameters.
- **Range:** split conformal prediction, calibrated on 2025.

Categories: Potential Loss (below 0%), Low Gain (0 to under 10%), Moderate Gain (10 to under 25%), Strong Gain (25% or more). More detail: [docs/model_documentation.md](docs/model_documentation.md)

## Training and evaluation

- Calendar split: train to 2024, validate on 2025, test on 2026.
- AdamW, learning-rate scheduling, gradient clipping, early stopping and best-epoch checkpoints.
- Recent IPOs weigh more, with a half-life of three years.
- Reported: MAE, MSE, RMSE, R², accuracy, precision, recall, F1, confusion matrix, range coverage, permutation importance, baselines and a walk-forward test for 2018 to 2026.

## Prediction workflow

1. The form or `POST /api/predict` sends the inputs. Pydantic checks types and ranges.
2. Inputs that did not exist at the chosen moment are ignored and listed in the response.
3. The stored preprocessing and the five networks produce the gain, category and range.
4. Listing price = issue price × (1 + gain / 100).
5. With FastAPI, the forecast is saved with a timestamp and model version. The Vercel site stores nothing on a server.

![Forecast page](docs/screenshots/forecast.png)

## Installation

You need Python 3.12 or 3.13, Node.js 20.9 or newer, and Git.

**Windows (PowerShell, also in the VS Code terminal)**

```powershell
git clone YOUR_GITHUB_URL
cd ipo-listing-gains-pytorch
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
copy .env.example .env
python scripts/prepare_data.py
```

If PowerShell blocks the activation script, run `Set-ExecutionPolicy -Scope Process RemoteSigned` first.

**macOS or Linux**

```bash
git clone YOUR_GITHUB_URL
cd ipo-listing-gains-pytorch
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env
python scripts/prepare_data.py
```

## Run locally

Terminal 1, the API at http://localhost:8000 (documentation at `/docs`):

```bash
uvicorn backend.main:app --reload
```

Terminal 2, the dashboard at http://localhost:3000:

```bash
cd frontend
npm install
npm run dev
```

The first start creates a local SQLite database and fills it. A trained model is included, so you do not have to train first.

## Train the model

```bash
python scripts/train_model.py                    # about two minutes on a laptop CPU
python scripts/train_model.py --no-activate      # train without switching the API to it
python scripts/train_model.py --dataset synthetic --version demo --no-activate
```

Each run writes `artifacts/<version>/` with weights (`state_dict`), preprocessing, metrics, loss history and a checksum manifest. The included version is about 0.3 MB, so Git LFS is not needed.

## Test

```bash
pytest          # 107 tests: data, features, model, prediction, API, database, uploads, export
ruff check .
cd frontend
npm test        # 12 tests: the built-in API must match PyTorch in 150 cases
```

Set `TEST_DATABASE_URL` to run the database tests on PostgreSQL as well.

## API

The built-in API on Vercel offers all `GET` addresses below plus `/api/predict` and `/api/data/upload`. Retraining and forecast history need FastAPI.

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Database and model status |
| GET | `/api/ipos` | Search, filter, sort and page through IPOs |
| GET | `/api/analytics/overview` | Headline numbers and latest listings |
| GET | `/api/analytics/sectors` | Gains per sector |
| GET | `/api/analytics/trends` | Yearly, monthly and issue-size summaries |
| GET | `/api/analytics/demand` | Points for subscription and GMP charts |
| POST | `/api/predict` | Forecast one IPO |
| GET | `/api/model/metrics` | Test results, baselines, loss curves |
| GET | `/api/model/info` | Architecture, features, settings |
| POST | `/api/data/upload` | Validate a CSV or Excel file |
| GET | `/api/data/uploads/{id}/processed` | Download the cleaned file |
| GET | `/api/data/template` | Synthetic sample file |
| POST | `/api/model/retrain` | Start retraining (admin key) |
| GET | `/api/predictions` | Forecast history (admin key) |

```bash
curl -X POST http://localhost:8000/api/predict -H "Content-Type: application/json" -d '{
  "scenario": "post_subscription", "company_name": "Example Industries",
  "sector": "Industrials & Capital Goods", "issue_price": 250, "issue_size_cr": 900,
  "gmp": 45, "qib_subscription": 62.5, "nii_subscription": 38.2, "retail_subscription": 9.4,
  "market_sentiment": "Neutral", "market_index_performance": 1.2 }'
```

## GitHub setup

Create an empty repository on GitHub, then run in the project folder:

```bash
git init
git add .
git status        # .env, datasets/raw and node_modules must not be listed
git commit -m "Initial IPO listing gains prediction project"
git branch -M main
git remote add origin YOUR_GITHUB_URL
git push -u origin main
```

GitHub Actions then runs the tests on PostgreSQL, builds the dashboard and builds the Docker image.

## Deployment

Import the repository in Vercel, set the root directory to `frontend` and deploy. No environment variable, database or second server is needed. Every push to `main` redeploys the site.

Running the FastAPI backend on Render as well is optional. Steps, checks and error fixes for both: [docs/deployment.md](docs/deployment.md)

## Screenshots

| Past listings | Model results |
|---|---|
| ![Analytics page](docs/screenshots/analytics.png) | ![Model page](docs/screenshots/model.png) |

## Limitations

- **Small dataset.** 806 IPOs are few for deep learning. Results can change noticeably from year to year.
- **GMP is noisy.** It is unofficial, trackers disagree, and the exact time of historical quotes cannot be proven. One tracker may partly reflect the last hours before listing.
- **Market regimes change.** In the walk-forward test the average miss ranged from 8 points in 2022 to 30 points in 2020.
- **Labels.** The 2006 to 2025 base file has no confirmed original source. Independent checks agree for most records, but not all.
- **Scope.** Mainboard IPOs only. SME issues, FPOs, REITs and InvITs are not covered.
- **Not a trading result.** Popular IPOs are allotted by lottery, and nobody can count on selling at the opening price.

## Future improvements

- Add audited financials (P/E, growth, debt) from SEBI prospectuses.
- Record GMP and subscription daily with timestamps to remove doubts about timing.
- Extend the dataset and model to SME IPOs.
- Track live forecasts against outcomes and alert when the error grows.
- Move the rate limiter and training jobs to Redis and a worker if traffic grows.

## Interview preparation

Concepts, a project walk-through and 30 questions with answers: [docs/interview_preparation.md](docs/interview_preparation.md)
