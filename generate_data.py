import numpy as np
import pandas as pd

def generate_customer_data(n_customers=1000, seed=42):
    np.random.seed(seed)
    
    customer_id = [f"CUST-{i:04d}" for i in range(1, n_customers + 1)]
    gender = np.random.choice(["Male", "Female"], size=n_customers)
    age = np.random.randint(18, 80, size=n_customers)
    tenure = np.random.randint(1, 72, size=n_customers)
    contract_type = np.random.choice(["Month-to-month", "One year", "Two year"], size=n_customers, p=[0.5, 0.25, 0.25])
    internet_service = np.random.choice(["DSL", "Fiber optic", "No"], size=n_customers, p=[0.4, 0.4, 0.2])
    tech_support = np.random.choice(["Yes", "No"], size=n_customers, p=[0.3, 0.7])
    
    # Align tech support with internet service
    tech_support = np.where(internet_service == "No", "No", tech_support)
    
    # Calculate monthly charges
    base_charges = np.where(internet_service == "Fiber optic", 85,
                           np.where(internet_service == "DSL", 50, 20))
    monthly_charges = base_charges + np.random.normal(0, 5, size=n_customers)
    monthly_charges = np.round(np.clip(monthly_charges, 15, 120), 2)
    
    # Calculate total charges
    total_charges = tenure * monthly_charges + np.random.normal(0, 10, size=n_customers)
    total_charges = np.round(np.clip(total_charges, 15, None), 2)
    
    # Define churn correlations
    churn_prob = 0.15
    churn_prob += np.where(contract_type == "Month-to-month", 0.35, 0.0)
    churn_prob += np.where(tenure < 12, 0.20, 0.0)
    churn_prob += np.where(monthly_charges > 80, 0.15, 0.0)
    churn_prob += np.where(tech_support == "No", 0.10, 0.0)
    churn_prob -= np.where(contract_type == "Two year", 0.15, 0.0)
    churn_prob -= np.where(tenure > 48, 0.15, 0.0)
    
    churn_prob = np.clip(churn_prob, 0.02, 0.95)
    churn = np.random.binomial(1, churn_prob)
    
    df = pd.DataFrame({
        "CustomerID": customer_id,
        "Gender": gender,
        "Age": age,
        "Tenure": tenure,
        "ContractType": contract_type,
        "InternetService": internet_service,
        "TechSupport": tech_support,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
        "Churn": churn
    })
    
    return df

if __name__ == "__main__":
    df = generate_customer_data()
    df.to_csv("customer_churn.csv", index=False)
    print(f"Dataset generated with {df.shape[0]} rows and saved to 'customer_churn.csv'.")
