from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "customer_churn.csv"
MODEL = ROOT / "churn_model.joblib"

def train():
    df = pd.read_csv(DATA)
    X, y = df.drop(columns="churn"), df["churn"]
    numeric = ["tenure_months", "monthly_charges", "support_tickets_last_3_months"]
    categorical = ["contract_type", "payment_method"]
    prep = ColumnTransformer([
        ("numeric", StandardScaler(), numeric),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical)
    ])
    model = Pipeline([
        ("preprocessing", prep),
        ("classifier", RandomForestClassifier(n_estimators=200, random_state=42,
                                              class_weight="balanced"))
    ])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    print(f"Accuracy: {accuracy_score(y_test, pred):.3f}")
    print("Confusion matrix:\\n", confusion_matrix(y_test, pred))
    print("Classification report:\\n", classification_report(y_test, pred))
    if len(set(y_test)) == 2:
        print(f"ROC-AUC: {roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]):.3f}")
    joblib.dump(model, MODEL)
    print(f"Saved model to: {MODEL}")

if __name__ == "__main__":
    train()
