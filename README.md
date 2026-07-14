# Customer Churn Prediction

Predict which customers are likely to stop using a service (telecom provider) using classification algorithms.

## Project Structure

- `churn_prediction.ipynb`: Main Jupyter Notebook containing data generation, EDA, preprocessing, and model training.
- `requirements.txt`: Python package dependencies.
- `make_notebook.py`: Helper script used to programmatically generate the notebook.

## How to Run

1. **Set up a Virtual Environment**:
   ```bash
   python -m venv venv
   ```
   - On Windows (PowerShell):
     ```powershell
     .\venv\Scripts\Activate.ps1
     ```
   - On Linux/macOS:
     ```bash
     source venv/bin/activate
     ```

2. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Launch Jupyter Notebook**:
   ```bash
   jupyter notebook
   ```
   Open `churn_prediction.ipynb` in your browser or Jupyter interface and run it cell-by-cell.

## Dataset Features

- `CustomerID`: Unique identifier for each customer.
- `Gender`: Male or Female.
- `Age`: Age of the customer.
- `Tenure`: Number of months the customer has stayed with the company.
- `ContractType`: Month-to-month, One year, Two year.
- `InternetService`: DSL, Fiber optic, No.
- `TechSupport`: Yes, No.
- `MonthlyCharges`: The amount charged to the customer monthly.
- `TotalCharges`: The total amount charged to the customer.
- `Churn`: Whether the customer churned (1) or not (0).
