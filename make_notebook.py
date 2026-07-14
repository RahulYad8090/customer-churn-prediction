import json
import os

def create_notebook():
    notebook = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# Customer Churn Prediction\n",
                    "\n",
                    "This project demonstrates a complete machine learning workflow to predict customer churn. We will:\n",
                    "1. Generate a realistic customer dataset.\n",
                    "2. Perform Exploratory Data Analysis (EDA) to understand churn patterns.\n",
                    "3. Preprocess the data (handling categorical features and scaling).\n",
                    "4. Train and compare three classification models: **Logistic Regression**, **Random Forest**, and **XGBoost**.\n",
                    "5. Evaluate performance using Accuracy, Recall, and ROC-AUC metrics."
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 1. Setup and Environment"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import numpy as np\n",
                    "import pandas as pd\n",
                    "import matplotlib.pyplot as plt\n",
                    "import seaborn as sns\n",
                    "\n",
                    "from sklearn.model_selection import train_test_split\n",
                    "from sklearn.preprocessing import StandardScaler\n",
                    "from sklearn.linear_model import LogisticRegression\n",
                    "from sklearn.ensemble import RandomForestClassifier\n",
                    "from xgboost import XGBClassifier\n",
                    "from sklearn.metrics import accuracy_score, recall_score, roc_auc_score, roc_curve, classification_report\n",
                    "\n",
                    "# Set style for plots\n",
                    "sns.set_theme(style=\"whitegrid\")\n",
                    "plt.rcParams[\"figure.figsize\"] = (10, 6)"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 2. Generate Customer Dataset\n",
                    "\n",
                    "We will simulate a dataset of 1,000 telecom customers with realistic behavior and relationships to make the classification task meaningful."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "np.random.seed(42)\n",
                    "n_customers = 1000\n",
                    "\n",
                    "# Generate features\n",
                    "customer_id = [f\"CUST-{i:04d}\" for i in range(1, n_customers + 1)]\n",
                    "gender = np.random.choice([\"Male\", \"Female\"], size=n_customers)\n",
                    "age = np.random.randint(18, 80, size=n_customers)\n",
                    "tenure = np.random.randint(1, 72, size=n_customers)  # tenure in months\n",
                    "contract_type = np.random.choice([\"Month-to-month\", \"One year\", \"Two year\"], size=n_customers, p=[0.5, 0.25, 0.25])\n",
                    "internet_service = np.random.choice([\"DSL\", \"Fiber optic\", \"No\"], size=n_customers, p=[0.4, 0.4, 0.2])\n",
                    "tech_support = np.random.choice([\"Yes\", \"No\"], size=n_customers, p=[0.3, 0.7])\n",
                    "\n",
                    "# Adjust tech_support to be 'No' if there is no internet service\n",
                    "tech_support = np.where(internet_service == \"No\", \"No\", tech_support)\n",
                    "\n",
                    "# Generate MonthlyCharges depending on internet service\n",
                    "base_charges = np.where(internet_service == \"Fiber optic\", 85,\n",
                    "                       np.where(internet_service == \"DSL\", 50, 20))\n",
                    "monthly_charges = base_charges + np.random.normal(0, 5, size=n_customers)\n",
                    "monthly_charges = np.round(np.clip(monthly_charges, 15, 120), 2)\n",
                    "\n",
                    "# TotalCharges = tenure * monthly_charges + noise\n",
                    "total_charges = tenure * monthly_charges + np.random.normal(0, 10, size=n_customers)\n",
                    "total_charges = np.round(np.clip(total_charges, 15, None), 2)\n",
                    "\n",
                    "# Calculate churn probability based on correlations\n",
                    "churn_prob = 0.15\n",
                    "churn_prob += np.where(contract_type == \"Month-to-month\", 0.35, 0.0)\n",
                    "churn_prob += np.where(tenure < 12, 0.20, 0.0)\n",
                    "churn_prob += np.where(monthly_charges > 80, 0.15, 0.0)\n",
                    "churn_prob += np.where(tech_support == \"No\", 0.10, 0.0)\n",
                    "churn_prob -= np.where(contract_type == \"Two year\", 0.15, 0.0)\n",
                    "churn_prob -= np.where(tenure > 48, 0.15, 0.0)\n",
                    "\n",
                    "# Clip probability between 0.02 and 0.95\n",
                    "churn_prob = np.clip(churn_prob, 0.02, 0.95)\n",
                    "\n",
                    "# Sample the binary churn variable using Bernoulli distribution\n",
                    "churn = np.random.binomial(1, churn_prob)\n",
                    "\n",
                    "# Create DataFrame\n",
                    "df = pd.DataFrame({\n",
                    "    \"CustomerID\": customer_id,\n",
                    "    \"Gender\": gender,\n",
                    "    \"Age\": age,\n",
                    "    \"Tenure\": tenure,\n",
                    "    \"ContractType\": contract_type,\n",
                    "    \"InternetService\": internet_service,\n",
                    "    \"TechSupport\": tech_support,\n",
                    "    \"MonthlyCharges\": monthly_charges,\n",
                    "    \"TotalCharges\": total_charges,\n",
                    "    \"Churn\": churn\n",
                    "})\n",
                    "\n",
                    "# Save to CSV\n",
                    "df.to_csv(\"customer_churn.csv\", index=False)\n",
                    "print(f\"Generated dataset with {df.shape[0]} records and saved to 'customer_churn.csv'\")\n",
                    "df.head()"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 3. Exploratory Data Analysis (EDA)\n",
                    "\n",
                    "Let's look at the statistics, class distribution, and identify relationships between our features and the target variable (`Churn`)."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "print(\"--- Dataset Info ---\")\n",
                    "df.info()\n",
                    "\n",
                    "print(\"\\n--- Class Balance ---\")\n",
                    "churn_counts = df[\"Churn\"].value_counts()\n",
                    "churn_pct = df[\"Churn\"].value_counts(normalize=True) * 100\n",
                    "for val, count in churn_counts.items():\n",
                    "    print(f\"Churn={val}: {count} ({churn_pct[val]:.2f}%)\")"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# Visualizing Churn Distribution\n",
                    "plt.figure(figsize=(6, 4))\n",
                    "sns.countplot(data=df, x=\"Churn\", palette=\"Set2\")\n",
                    "plt.title(\"Customer Churn Distribution\")\n",
                    "plt.xlabel(\"Churn (0 = No, 1 = Yes)\")\n",
                    "plt.ylabel(\"Count\")\n",
                    "plt.show()"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# Churn Rate by Contract Type\n",
                    "plt.figure(figsize=(8, 5))\n",
                    "sns.barplot(data=df, x=\"ContractType\", y=\"Churn\", ci=None, palette=\"viridis\")\n",
                    "plt.title(\"Churn Rate by Contract Type\")\n",
                    "plt.ylabel(\"Churn Rate (Mean Churn)\")\n",
                    "plt.xlabel(\"Contract Type\")\n",
                    "plt.show()"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# Tenure Distribution by Churn\n",
                    "plt.figure(figsize=(8, 5))\n",
                    "sns.boxplot(data=df, x=\"Churn\", y=\"Tenure\", palette=\"pastel\")\n",
                    "plt.title(\"Tenure Distribution by Churn Status\")\n",
                    "plt.xlabel(\"Churn (0 = No, 1 = Yes)\")\n",
                    "plt.ylabel(\"Tenure (Months)\")\n",
                    "plt.show()"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 4. Data Preprocessing\n",
                    "\n",
                    "We need to transform our data into a numerical format suitable for machine learning models. This involves:\n",
                    "- Dropping identifier columns (`CustomerID`).\n",
                    "- Encoding categorical features using one-hot encoding.\n",
                    "- Splitting the data into training and testing sets.\n",
                    "- Scaling numerical features."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# 1. Drop CustomerID\n",
                    "df_prep = df.drop(columns=[\"CustomerID\"])\n",
                    "\n",
                    "# 2. Convert categorical variables with One-Hot Encoding\n",
                    "categorical_cols = [\"Gender\", \"ContractType\", \"InternetService\", \"TechSupport\"]\n",
                    "df_prep = pd.get_dummies(df_prep, columns=categorical_cols, drop_first=True)\n",
                    "\n",
                    "# 3. Split into features (X) and target (y)\n",
                    "X = df_prep.drop(columns=[\"Churn\"])\n",
                    "y = df_prep[\"Churn\"]\n",
                    "\n",
                    "# 4. Train-Test Split (80% train, 20% test)\n",
                    "X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)\n",
                    "\n",
                    "# 5. Scale numerical features\n",
                    "numerical_cols = [\"Age\", \"Tenure\", \"MonthlyCharges\", \"TotalCharges\"]\n",
                    "scaler = StandardScaler()\n",
                    "X_train[numerical_cols] = scaler.fit_transform(X_train[numerical_cols])\n",
                    "X_test[numerical_cols] = scaler.transform(X_test[numerical_cols])\n",
                    "\n",
                    "print(f\"Training set shape: {X_train.shape}\")\n",
                    "print(f\"Testing set shape: {X_test.shape}\")\n",
                    "X_train.head()"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 5. Model Training & Evaluation\n",
                    "\n",
                    "We train three models:\n",
                    "1. **Logistic Regression**\n",
                    "2. **Random Forest Classifier**\n",
                    "3. **XGBoost Classifier**\n",
                    "\n",
                    "We will evaluate each model based on **Accuracy**, **Recall**, and **ROC-AUC**."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "models = {\n",
                    "    \"Logistic Regression\": LogisticRegression(random_state=42),\n",
                    "    \"Random Forest\": RandomForestClassifier(random_state=42),\n",
                    "    \"XGBoost\": XGBClassifier(random_state=42, eval_metric=\"logloss\")\n",
                    "}\n",
                    "\n",
                    "results = {}\n",
                    "plt.figure(figsize=(10, 8))\n",
                    "\n",
                    "for name, model in models.items():\n",
                    "    # Train the model\n",
                    "    model.fit(X_train, y_train)\n",
                    "    \n",
                    "    # Predict\n",
                    "    y_pred = model.predict(X_test)\n",
                    "    y_prob = model.predict_proba(X_test)[:, 1]\n",
                    "    \n",
                    "    # Calculate Metrics\n",
                    "    acc = accuracy_score(y_test, y_pred)\n",
                    "    rec = recall_score(y_test, y_pred)\n",
                    "    auc = roc_auc_score(y_test, y_prob)\n",
                    "    \n",
                    "    results[name] = {\n",
                    "        \"Accuracy\": acc,\n",
                    "        \"Recall\": rec,\n",
                    "        \"ROC-AUC\": auc\n",
                    "    }\n",
                    "    \n",
                    "    # Plot ROC curve\n",
                    "    fpr, tpr, _ = roc_curve(y_test, y_prob)\n",
                    "    plt.plot(fpr, tpr, label=f\"{name} (AUC = {auc:.3f})\")\n",
                    "\n",
                    "# Complete ROC Plot\n",
                    "plt.plot([0, 1], [0, 1], 'k--', label=\"Random Guessing\")\n",
                    "plt.xlim([0.0, 1.0])\n",
                    "plt.ylim([0.0, 1.05])\n",
                    "plt.xlabel(\"False Positive Rate\")\n",
                    "plt.ylabel(\"True Positive Rate\")\n",
                    "plt.title(\"ROC Curves Comparison\")\n",
                    "plt.legend(loc=\"lower right\")\n",
                    "plt.show()"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 6. Model Comparison & Conclusion"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# Print comparison table\n",
                    "df_results = pd.DataFrame(results).T\n",
                    "print(\"--- Model Evaluation Results ---\")\n",
                    "print(df_results.round(4))\n",
                    "\n",
                    "print(\"\\n--- Classification Report for the Best Model (highest ROC-AUC) ---\")\n",
                    "best_model_name = df_results[\"ROC-AUC\"].idxmax()\n",
                    "best_model = models[best_model_name]\n",
                    "y_pred_best = best_model.predict(X_test)\n",
                    "print(classification_report(y_test, y_pred_best))"
                ]
            }
        ],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "name": "python",
                "version": "3.8"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 4
    }
    
    output_path = "churn_prediction.ipynb"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(notebook, f, indent=1)
    
    print(f"Jupyter Notebook successfully created at: {os.path.abspath(output_path)}")

if __name__ == "__main__":
    create_notebook()
