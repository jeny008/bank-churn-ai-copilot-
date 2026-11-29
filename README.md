# Bank Churn AI Copilot

An end-to-end educational portfolio project combining a public bank-customer churn benchmark, classical ML, cross-validation, threshold selection, SHAP explanations, and an optional Groq-powered retention copilot.

> **Dataset honesty:** This repository uses a publicly mirrored Bank Customer Churn Modelling benchmark (10,000 rows). It is not live bank data, not sourced from a production bank, and contains no confidential customer records. It should not be described as a real bank's internal dataset.

## Features

- Streamlit executive dashboard, customer prediction form, model evaluation and dataset explorer
- Random Forest and Extra Trees comparison
- Preprocessing pipeline with numeric imputation/scaling and categorical imputation/one-hot encoding
- Stratified 5-fold cross-validation on the training partition
- Out-of-fold probability generation and F2-based decision-threshold selection
- One held-out test evaluation after model selection
- SHAP TreeExplainer waterfall explanation (best-effort; SHAP compatibility depends on package versions)
- Groq Llama 3.3 retention copilot, with a transparent local fallback if no API key is configured
- Unit tests, Dockerfile, docker-compose and GitHub Actions test workflow

## Dataset and attribution

The app downloads `Churn_Modelling.csv` on first run from the public GitHub mirror:
- Dataset mirror: https://github.com/zunicd/Bank-Churn-Prediction
- Raw CSV: https://raw.githubusercontent.com/zunicd/Bank-Churn-Prediction/master/Resources/Churn_Modelling.csv

The source CSV includes `RowNumber`, `CustomerId`, and `Surname`; these identifiers are excluded. Only the ten modelling features and `Exited` target are retained. The app normalizes the column names and saves the cleaned copy as `data/bank_churn_public.csv`.

The original benchmark is commonly distributed as a Kaggle Bank Customer Churn Modelling dataset. Confirm the source dataset's terms before redistributing it publicly. This project links to the public mirror rather than claiming ownership of the dataset.

## Run locally on macOS

Requirements: Python 3.11 or 3.12 recommended; internet access on first run to fetch the dataset.

```bash
unzip bank-churn-ai-copilot-resume-upgrade.zip
cd bank-churn-streamlit-portfolio
chmod +x run_mac.sh
./run_mac.sh
```

Open the Streamlit URL shown in the terminal, usually http://localhost:8501.

Manual setup:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python -c "from src.training import train_models; print(train_models(force=True)['test_scores'])"
streamlit run app.py
```

If the dataset download fails, manually download the CSV from the raw CSV link above and save it as `data/bank_churn_public.csv`. For an offline UI smoke test only, run `export USE_SYNTHETIC_DATA=true` before starting the app; synthetic results must not be presented as public-dataset results.

## Configure Groq (optional)

```bash
cp .env.example .env
```

Add your key to `.env`:

```env
GROQ_API_KEY=your_groq_api_key
```

Restart Streamlit. Without a key, the app uses the local rule-based fallback. Never commit `.env`.

## Run tests

```bash
pytest -q
```

## Run with Docker

```bash
cp .env.example .env
docker compose up --build
```

Open http://localhost:8501. Docker first-run training downloads the dataset if it is not already mounted in `data/`.

## Model methodology

1. Hold out 20% of the dataset as a final test set using stratification.
2. Compare Random Forest and Extra Trees using stratified 5-fold CV on the remaining training partition.
3. Generate out-of-fold probabilities on training data only.
4. Select a classification threshold by maximizing F2 score on those out-of-fold probabilities. This weights recall more heavily than precision for a churn-screening use case.
5. Refit each candidate on the full training partition.
6. Report test-set metrics (accuracy, precision, recall, F1, ROC-AUC, PR-AUC and confusion-matrix counts). The best model is selected by mean CV ROC-AUC, not by test-set performance.

Thresholds are operating points for a human-review queue, not automatic actions. Changing the threshold changes precision/recall trade-offs. The held-out test set must not be used to choose a threshold.

## Limitations and responsible use

- This is a static public benchmark with a limited feature set and no temporal history, churn reasons, customer interactions or intervention outcomes.
- Public benchmark metrics do not establish performance on a real bank's current customer population.
- SHAP explains the fitted model's behavior; it does not establish causation.
- Demographic features may create fairness concerns. This project is not a production credit, pricing, eligibility or service-access system.
- Use predictions only as a learning/demo aid and require human review for any hypothetical retention outreach.
- Groq output can be incorrect; review all suggestions and follow applicable policies.

## Suggested resume wording

"Built a Streamlit-based bank customer churn decision-support prototype using a public 10K-row benchmark; compared Random Forest and Extra Trees with stratified 5-fold cross-validation, selected an F2-optimized operating threshold from training-only out-of-fold predictions, evaluated on a held-out test set, added SHAP explanations and an optional Groq-powered retention assistant."

Only include measured metrics in your resume after running the project locally and checking `reports/evaluation_report.json`.
