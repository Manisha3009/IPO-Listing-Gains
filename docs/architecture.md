# Architecture

## Components

```mermaid
flowchart TB
    subgraph data [Data layer]
        S[config/data_sources.yaml] --> I[src/data/ingestion.py]
        I --> V[src/data/validation.py]
        V --> P[(datasets/processed/ipo_real.csv)]
    end
    subgraph ml [Model layer]
        P --> F[src/features/feature_engineering.py]
        F --> A[src/models/anchor.py]
        A --> T[src/training/train.py]
        T --> E[src/training/evaluate.py]
        E --> R[(artifacts/version)]
    end
    subgraph api [Backend]
        R --> Q[src/inference/predict.py]
        Q --> PS[backend/services]
        PS --> RT[backend/routes]
        PS <--> DB[(PostgreSQL or SQLite)]
        P --> SD[database/seed.py] --> DB
    end
    RT <-->|JSON over HTTPS| W[frontend, Next.js]
```

| Folder | Responsibility |
|---|---|
| `src/data` | Download, merge, validate, clean, preprocess, PyTorch datasets |
| `src/features` | Feature formulas, listing history, time rules |
| `src/models` | Shared trunk, regression head, category head, anchor |
| `src/training` | Loss, loops, early stopping, metrics, baselines, calibration, pipeline |
| `src/inference` | Save, verify, load and use model versions |
| `backend` | Settings, security, routes, schemas, services |
| `database` | Tables, connection handling, seeding, SQL schema |
| `frontend` | Dashboard with seven pages |

## Life of a forecast

```mermaid
sequenceDiagram
    participant U as Browser
    participant A as FastAPI
    participant M as Model bundle
    participant D as Database
    U->>A: POST /api/predict
    A->>A: rate limit, Pydantic validation, scenario rules
    A->>M: one-row table
    M->>M: features, fill, scale, 5 networks, average
    M-->>A: gain, category, range
    A->>D: store forecast, inputs and model version
    A-->>U: JSON with warnings and ignored inputs
```

A database problem while storing is logged and does not hide the forecast.

## Design decisions

**One dashboard in Next.js.** The first plan listed Streamlit pages and a separate Next.js site. Vercel cannot host a Streamlit process, and two copies of the same seven pages would have to be kept in step. All pages are therefore in Next.js, with Plotly charts.

**Two ways to serve one model.** The live site runs only on Vercel. `scripts/export_vercel.py` writes the PyTorch weights, preprocessing settings and display data as JSON, and `frontend/lib/server/engine.ts` repeats the forward pass in TypeScript. The network is small, so a forecast needs no PyTorch, no second server and no waiting for a sleeping one. FastAPI with PyTorch and PostgreSQL stays available for local work, stored forecasts and retraining. Both offer the same API. The dashboard uses FastAPI if `NEXT_PUBLIC_API_URL` is set, and its built-in API otherwise.

The risk of two implementations is that they drift apart. Three checks prevent it: 150 exported PyTorch answers must be reproduced in `npm test`, a Python test compares the exported files with the active model, and both run in CI.

**Preprocessing as JSON.** Scikit-learn learns medians, limits and scales. They are saved as plain numbers and applied with NumPy. Loading a pickle can run hidden code and breaks between library versions. JSON does neither, and the API needs less memory. A test proves that both routes give the same output.

**Checksums on model files.** `manifest.json` stores a SHA-256 for each file. A damaged or edited file is refused, `/health` returns 503, and Render keeps the previous deployment.

**Retraining is separate from prediction.** `POST /api/model/retrain` needs the admin key and starts one background job. A new version replaces the active one only if its validation error is at most 5% worse. Forecast requests never train.

**Honest inputs.** The API lists every value that it ignored and why, for example a P/E without training data.

## Database tables

| Table | Content |
|---|---|
| `ipos` | Historical records with source and time stamps |
| `ipo_features` | Engineered features per IPO and scenario |
| `predictions` | Forecast history with inputs, output, model version and time |
| `model_versions` | Trained versions and their metrics |
| `training_history` | Retraining jobs and their outcome |
| `dataset_uploads` | Validation reports. Cleaned rows are cleared after about 24 hours |

## Security

- Secrets come from environment variables. `.env` is ignored by Git.
- Admin endpoints compare `X-API-Key` in constant time. Without a configured key they are switched off.
- CORS allows only configured websites.
- Rate limits per client: 30 forecasts, 10 uploads and 240 reads per minute.
- Uploads: extension and content check, 5 MB and 5,000 rows, limit on unpacked Excel size. Formula-like text is neutralised in exported files.
- Database access uses SQLAlchemy parameters only.
- Logs contain method, path, status and duration. They contain no inputs, keys or addresses.

Known limits: the rate limiter counts per process, and behind a proxy it trusts the forwarded address, which a determined client can fake. A larger deployment would use Redis and an API gateway.
