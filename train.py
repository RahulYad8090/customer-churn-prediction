import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, recall_score, roc_auc_score, roc_curve, classification_report

def train_and_evaluate():
    if not os.path.exists("customer_churn.csv"):
        print("Error: 'customer_churn.csv' not found. Please run 'generate_data.py' first.")
        return

    df = pd.read_csv("customer_churn.csv")
    os.makedirs("images", exist_ok=True)
    
    # Preprocessing
    df_prep = df.drop(columns=["CustomerID"])
    categorical_cols = ["Gender", "ContractType", "InternetService", "TechSupport"]
    df_prep = pd.get_dummies(df_prep, columns=categorical_cols, drop_first=True)
    
    X = df_prep.drop(columns=["Churn"])
    y = df_prep["Churn"]
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Scale numerical features
    numerical_cols = ["Age", "Tenure", "MonthlyCharges", "TotalCharges"]
    scaler = StandardScaler()
    X_train = X_train.copy()
    X_test = X_test.copy()
    X_train[numerical_cols] = scaler.fit_transform(X_train[numerical_cols])
    X_test[numerical_cols] = scaler.transform(X_test[numerical_cols])
    
    # Models
    models = {
        "Logistic Regression": LogisticRegression(random_state=42),
        "Random Forest": RandomForestClassifier(random_state=42),
        "XGBoost": XGBClassifier(random_state=42, eval_metric="logloss")
    }
    
    results = {}
    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(10, 8))
    
    for name, model in models.items():
        # Train
        model.fit(X_train, y_train)
        
        # Predict
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        
        # Evaluate
        acc = accuracy_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_prob)
        
        results[name] = {
            "Accuracy": acc,
            "Recall": rec,
            "ROC-AUC": auc
        }
        
        # Plot ROC curve
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        plt.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})")
        
    plt.plot([0, 1], [0, 1], 'k--', label="Random Guessing")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves Comparison")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig("images/roc_curves.png", dpi=150)
    plt.close()
    
    # Show Results
    df_results = pd.DataFrame(results).T
    print("--- Model Evaluation Results ---")
    print(df_results.round(4))
    
    best_model_name = df_results["ROC-AUC"].idxmax()
    print(f"\n--- Classification Report for Best Model ({best_model_name}) ---")
    best_model = models[best_model_name]
    y_pred_best = best_model.predict(X_test)
    print(classification_report(y_test, y_pred_best))

if __name__ == "__main__":
    train_and_evaluate()
