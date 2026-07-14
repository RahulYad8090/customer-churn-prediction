import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def run_eda():
    if not os.path.exists("customer_churn.csv"):
        print("Error: 'customer_churn.csv' not found. Please run 'generate_data.py' first.")
        return

    df = pd.read_csv("customer_churn.csv")
    os.makedirs("images", exist_ok=True)
    
    print("--- Dataset Info ---")
    df.info()
    
    print("\n--- Class Balance ---")
    counts = df["Churn"].value_counts()
    pcts = df["Churn"].value_counts(normalize=True) * 100
    for val, count in counts.items():
         print(f"Churn={val}: {count} ({pcts[val]:.2f}%)")

    sns.set_theme(style="whitegrid")
    
    # 1. Churn Distribution
    plt.figure(figsize=(6, 4))
    sns.countplot(data=df, x="Churn", hue="Churn", palette="Set2", legend=False)
    plt.title("Customer Churn Distribution")
    plt.xlabel("Churn (0 = No, 1 = Yes)")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig("images/churn_distribution.png", dpi=150)
    plt.close()
    
    # 2. Churn Rate by Contract Type
    plt.figure(figsize=(8, 5))
    sns.barplot(data=df, x="ContractType", y="Churn", hue="ContractType", errorbar=None, palette="viridis", legend=False)
    plt.title("Churn Rate by Contract Type")
    plt.ylabel("Churn Rate")
    plt.xlabel("Contract Type")
    plt.tight_layout()
    plt.savefig("images/churn_by_contract.png", dpi=150)
    plt.close()
    
    # 3. Tenure Boxplot
    plt.figure(figsize=(8, 5))
    sns.boxplot(data=df, x="Churn", y="Tenure", hue="Churn", palette="pastel", legend=False)
    plt.title("Tenure Distribution by Churn Status")
    plt.xlabel("Churn (0 = No, 1 = Yes)")
    plt.ylabel("Tenure (Months)")
    plt.tight_layout()
    plt.savefig("images/tenure_boxplot.png", dpi=150)
    plt.close()
    
    print("\nVisualizations saved successfully to the 'images/' directory.")

if __name__ == "__main__":
    run_eda()
