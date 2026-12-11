# Customer Churn Prediction

A learning project that predicts whether a customer may churn using tenure, monthly charges,
recent support tickets, contract type, and payment method. A Flask API exposes predictions.

## Important data note
`data/customer_churn.csv` is a **synthetic sample dataset generated for learning**.
It is not real customer or financial-services data. Model metrics are demonstration-only and
must not be represented as production or business results.

## Tech stack
Python, Pandas, NumPy, scikit-learn, Random Forest, preprocessing pipeline, classification
metrics, Flask REST API, joblib, unittest.

## Setup
```bash
python -m venv .venv
# Windows:
.venv\\Scripts\\activate
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
```

## Train the model
```bash
python src/train.py
```

## Start the API
```bash
python src/app.py
```
The API runs locally at `http://127.0.0.1:5000`.

## Test the health endpoint
```bash
curl http://127.0.0.1:5000/health
```

## Send a prediction request
```bash
curl -X POST http://127.0.0.1:5000/predict -H "Content-Type: application/json" -d "{\"tenure_months\":8,\"monthly_charges\":95.5,\"support_tickets_last_3_months\":3,\"contract_type\":\"Month-to-month\",\"payment_method\":\"Electronic check\"}"
```

## Run tests
```bash
python -m unittest discover -s tests -v
```

## Suggested next improvements
- Evaluate on a real, licensed dataset and check class imbalance.
- Add input range validation and API integration tests.
- Compare Logistic Regression with Random Forest.
- Add cross-validation and explain model limitations.
