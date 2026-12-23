# Interview preparation

Read this together with the code. Each answer names the file it refers to, so you can open it and explain it line by line.

## The project in one minute

"I built a system that forecasts how an Indian IPO will open on listing day. I collected 806 real IPOs from 2006 to 2026 and found serious errors in two public datasets before training. A PyTorch multi-task network starts from the grey market premium and learns a correction. It predicts the gain, a category and a calibrated range. On 98 IPOs from 2026 it missed by 9.8 points on average. That beats ridge regression and random forest at about 11.6, but it only equals using the grey market premium directly, and my dashboard says so. A Next.js dashboard on Vercel runs the exported model, and a FastAPI backend with PostgreSQL offers the same API for local use and retraining."

## The project from beginning to end

1. **Plan.** Two prediction moments, because the available information differs before and after subscription.
2. **Data** (`src/data/ingestion.py`). Pinned downloads with checksums, joins by company name and date, trust tests for GMP.
3. **Validation** (`src/data/validation.py`). Types, duplicates, impossible values, order of dates, recomputed gains.
4. **Features** (`src/features/feature_engineering.py`). Seventeen documented numeric features (four of them waiting for data) plus the sector. Past listings are cut at each prediction date.
5. **Model** (`src/models/`). Anchor, shared trunk, two heads.
6. **Training** (`src/training/train.py`). Weighted loss, AdamW, scheduling, early stopping, five seeds.
7. **Evaluation** (`src/training/evaluate.py`). 2026 hold-out, baselines, walk-forward, permutation importance, range calibration.
8. **Artifacts** (`src/inference/predict.py`). `state_dict`, JSON preprocessing, metrics and SHA-256 manifest.
9. **API** (`backend/`). Validation, forecasts, analytics, uploads, protected retraining.
10. **Database** (`database/`). Six tables with SQLAlchemy, used with FastAPI.
11. **Dashboard** (`frontend/`). Seven pages in Next.js with Plotly.
12. **Quality.** 107 Python tests, 12 TypeScript tests, linting and GitHub Actions.
13. **Deployment** (`scripts/export_vercel.py`, `frontend/lib/server/`). Exported weights run inside the site on Vercel.

## Concepts

**What is an IPO?**
An initial public offering is the first sale of a company's shares to the public. In India a mainboard IPO is open for about three working days, and the shares then list on NSE and BSE.

**What are IPO listing gains?**
The change from the issue price to the price on listing day. This project uses the opening price: `100 × (open / issue price - 1)`. Issue price ₹100 and opening price ₹120 mean a 20% gain.

**What is GMP?**
The grey market premium is the extra amount people pay for the shares in an unofficial market before listing. It is unregulated and trackers disagree, but it is the strongest single signal in the data (rank correlation of 0.80 with the gain).

**What is subscription demand?**
The number of shares applied for divided by the shares on offer. "50 times" means demand was 50 times the supply. It is published for institutions (QIB), wealthy investors (NII) and retail investors.

**What is feature engineering?**
Turning raw columns into inputs a model can use well. Example: ₹50 of GMP means something different at an issue price of ₹100 than at ₹1,000, so the model sees GMP as a share of the issue price.

**Why PyTorch?**
The model is not a standard one. It adds an anchor to one head and feeds the result into an ordered category head with its own learned spread. PyTorch lets me write that in plain Python and handles the gradients.

**What is a neural network?**
A chain of simple steps: multiply inputs by weights, add a bias, apply a non-linear function, repeat. Training adjusts the weights so that the output comes close to the known answers.

**What is forward propagation?**
Passing inputs through the layers to get an output. In the code it is `output = model(batch.features, batch.anchor)`.

**What is backpropagation?**
Computing how much each weight contributed to the loss, using the chain rule from the last layer to the first. `loss.backward()` does this, and `optimizer.step()` then changes the weights.

**Why ReLU?**
`max(0, x)` is fast and keeps gradients alive for positive values. Without a non-linear function, several linear layers would collapse into one.

**Why dropout?**
It switches off random units during training, here 50%. The network cannot depend on single units, which matters with only 611 training rows. It is off during prediction.

**What is overfitting?**
The model learns noise in the training data and does worse on new data. The loss chart shows it: training loss keeps falling while validation loss turns up. Counter-measures here are a small network, dropout, weight decay, early stopping and an ensemble.

**What is data leakage?**
Using information that would not be known at prediction time. Examples: the listing price as an input, scaling with test data, or a sector average that contains later IPOs.

**Why use time-based validation?**
The model will be used on future IPOs. A random split mixes past and future market phases, so it answers a different question.

**What is MAE?**
The average size of the error. 9.8 means the forecast is off by 9.8 percentage points on average.

**What is RMSE?**
The square root of the average squared error. Large misses count more. 15.0 against an MAE of 9.8 shows that a few IPOs were missed by a lot.

**What is R-squared?**
The share of variation explained compared with always predicting the mean. 1 is perfect, 0 equals the mean, below 0 is worse than the mean. This model reaches 0.60.

**How does the prediction API work?**
`POST /api/predict` receives JSON. Pydantic checks it, the service removes inputs that do not belong to the scenario, the model bundle computes the forecast, and the API returns gain, price, category, range and warnings. The forecast is stored with a time stamp.

**How is the model deployed?**
The live site runs on Vercel. After training, a script exports the PyTorch weights and the preprocessing settings to JSON. A server function in the Next.js project repeats the forward pass in TypeScript, so no Python server is needed. 150 test cases check that the result matches PyTorch. The same model can also run in FastAPI with PyTorch, which I use locally for stored forecasts and retraining.

**How does the frontend communicate with the backend?**
The browser calls a REST API with `fetch` and gets JSON. On Vercel the API is part of the same site, so no CORS is needed. If `NEXT_PUBLIC_API_URL` is set, the same pages call a FastAPI server instead. CORS on that server then allows only the dashboard's address.

**What challenges occurred during development?**
- A popular dataset had wrong labels because of stock splits.
- One GMP source had shifted columns in 2024 and scrambled rows in 2022.
- The first network was worse than simply using the GMP, which led to the anchor design.
- The category sometimes contradicted the percentage, which led to a new decision rule.
- Tests found real bugs, for example a year filter that was silently ignored and an endless number that crashed the error message.

**What improvements can be made?**
Audited financials from prospectuses, daily GMP snapshots with time stamps, SME IPOs, monitoring of live forecasts, and a separate worker for training.

## 30 technical questions and answers

**1. How did you make sure that no feature uses future information?**
Each scenario has a prediction date. `ListingHistory` only returns listings strictly before it, and index values use closes up to that date. Tests change an IPO's outcome and check that its own features stay the same, and remove later IPOs and check that earlier features stay the same.

**2. Why did you reject the Moneycontrol dataset?**
41 of 243 checkable gains were wrong by more than 5 points. The listing price was adjusted for later splits and bonuses, the issue price was not. Jubilant Foodworks shows -84%, but it gained 58% at the close.

**3. How did you notice it?**
A loss of 84% on listing day is not plausible for a well-subscribed issue. I calculated that ₹229 divided by 10 gives exactly the value in the file, and then compared the whole file with another source.

**4. Why does your model use an anchor?**
Only 142 training IPOs have a verified GMP. That is too few to learn the relation from zero. Starting from the GMP and learning a correction reduced the validation error clearly. The idea is the same as in residual learning.

**5. What happens if the user does not know the GMP?**
A ridge regression, fitted on training rows with a GMP, estimates the level that the subscription figures normally go with. A flag tells the network that the value is estimated. The average error rises from 7.3 to 13.7 points, and the user sees a warning.

**6. Your network does not beat the GMP. Why use it?**
For point accuracy with a known GMP there is no advantage today, and I report that. The network adds a calibrated range, handles a missing GMP, gives categories, and can learn more when more GMP data arrives. In production I would ship the simpler model if the gap stayed.

**7. Why Huber loss instead of MSE?**
MSE squares errors, so a few listings above 100% would dominate. Huber is quadratic for small errors and linear for large ones.

**8. Why transform the target with asinh?**
Gains range from -35% to +250%. `asinh(x / 20)` compresses the extremes, works for negative numbers unlike a logarithm, and can be inverted exactly.

**9. How does the multi-task loss work?**
Total loss = Huber loss + 0.5 × cross-entropy. Both tasks share the trunk, so the category task acts as extra guidance for the same hidden features.

**10. Why not a normal softmax layer for the categories?**
The categories are ranges of the predicted number. An ordered head uses the forecast and a learned spread to compute the share of each range. In my tests on earlier years accuracy rose from about 46% to 53%.

**11. Is the category score a probability?**
Not a calibrated one, so the API does not show it as confidence. For uncertainty I return a range whose coverage was checked on the test set.

**12. Explain the prediction range.**
Split conformal prediction. On 2025 IPOs I divide each error by the network's expected spread, take the 80% quantile of these ratios, and use it to scale the spread of new forecasts. On 2026 IPOs 81% of outcomes were inside.

**13. When would that range fail?**
When new IPOs differ from the calibration year, for example in a crash. The method assumes that both come from similar conditions.

**14. Why does the ensemble have five networks?**
With little data, results depend on the random start. Averaging several seeds lowers that variance. Five small networks are still fast.

**15. Which regularisation do you use?**
Dropout, weight decay through AdamW, early stopping, batch normalisation, gradient clipping, a small network and averaging.

**16. AdamW or Adam?**
AdamW applies weight decay directly to the weights instead of mixing it into the gradient. The decay then works as intended with adaptive learning rates.

**17. How does early stopping work in your code?**
`train_member` keeps a copy of the weights whenever validation loss improves. After 35 epochs without progress it stops and returns the best copy.

**18. Why is training loss sometimes higher than validation loss?**
Training loss is measured with dropout switched on and on weighted rows. Validation runs with the full network.

**19. How do you handle missing values?**
Median from the training rows plus a missing flag. Features with fewer than 60 training values are dropped, and the API tells the user which inputs it ignored.

**20. Why save preprocessing as JSON and not with pickle?**
Unpickling can run hidden code and often breaks after a library update. JSON holds only numbers. A test compares my NumPy version with the Scikit-learn pipeline.

**21. What does `weights_only=True` do?**
`torch.load` then accepts only tensors and simple containers. A manipulated model file cannot run code. The checksum is checked before that.

**22. Which test would you show me first?**
`test_no_feature_reads_the_outcome` in `tests/test_features.py`. It proves the most important claim of the project in a few lines.

**23. How is the retraining endpoint protected?**
It needs an API key from an environment variable, compared in constant time. Only one job can run. A new model goes live only if its validation error is at most 5% worse than the current one.

**24. How do you protect the upload endpoint?**
Size and row limits, extension and content checks, a limit on unpacked Excel size, safe file names, rate limits and neutralised formulas in exports. Public uploads never change the dataset.

**25. How do you prevent SQL injection?**
SQLAlchemy sends values as parameters. Sort columns come from a fixed list, and wildcard characters in the search are escaped.

**26. Why both SQLite and PostgreSQL?**
SQLite needs no setup on a laptop. PostgreSQL handles parallel users and persistent storage in production. The same tests run on both.

**27. What does permutation importance show?**
How much the error grows when one input is shuffled. GMP adds 7.8 points and subscription 6.2. I shuffle raw inputs, because features built from the same input would otherwise hide each other's effect.

**28. What does your walk-forward test add?**
The model is trained again for each year from 2018 to 2026 on earlier data only. It beats the median every year, but the error ranges from 8 to 30 points. One test year alone would hide that.

**29. What would you monitor in production?**
Average error on new listings against the GMP and the median, coverage of the range, shifts in the inputs, missing GMP rate, response times and failures.

**30. What is the weakest part of your project?**
The data. The older records have no confirmed original source, GMP time stamps cannot be fully proven, and financial ratios are missing. After the first look at the test results I also changed the category rule. It was justified by earlier years, but I name it because the test set was no longer completely untouched for that one metric.

**Extra: Why not run PyTorch on Vercel?**
A serverless function has a size limit, and PyTorch is far larger than this model needs. Two small layers are only multiplications, additions and ReLU, so I export the weights and calculate them directly. The cost is a second implementation, which I control with parity tests.

## Before the interview

- Run the project yourself and change one thing, for example a category limit or a layer size. Retrain and explain the difference.
- Be ready to write the training loop on a whiteboard: forward, loss, `zero_grad`, `backward`, `step`.
- Know the numbers in the results table and why the GMP row is on top.
- Say openly which tools and AI assistance you used. Interviewers value understanding, and honest answers are easier to defend.
