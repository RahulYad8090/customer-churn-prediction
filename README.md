# Customer Churn Prediction

Predict which customers are likely to stop using a service (telecom provider) using classification algorithms. This project is structured as a modular pipeline with clean, production-like Python scripts.

## Project Structure

- `churn_prediction.ipynb`: Complete Jupyter Notebook containing data generation, EDA, preprocessing, and modeling.
- `generate_data.py`: Programmatically creates a realistic synthetic telecom customer dataset (`customer_churn.csv`).
- `eda.py`: Performs Exploratory Data Analysis, printing statistics and saving key visualizations to `images/`.
- `train.py`: Preprocesses features, splits the data, trains Logistic Regression, Random Forest, and XGBoost classifiers, and prints performance metrics.
- `requirements.txt`: Python package dependencies.
- `images/`: Directory containing saved visualizations generated from the pipeline.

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

---

## Getting Started

### 1. Set up a Virtual Environment
```bash
python -m venv venv
```
- **Windows (PowerShell)**:
  ```powershell
  .\venv\Scripts\Activate.ps1
  ```
- **Linux/macOS**:
  ```bash
  source venv/bin/activate
  ```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the Pipeline or Notebook
You can choose to run the interactive Jupyter Notebook or execute the Python scripts sequentially:

#### Option A: Run the Jupyter Notebook
```bash
jupyter notebook
```
Open `churn_prediction.ipynb` in your browser and execute cells sequentially.

#### Option B: Run the Python Scripts
Run the scripts in order:
```bash
# 1. Generate the dataset
python generate_data.py

# 2. Run EDA and output visualizations
python eda.py

# 3. Train models and evaluate
python train.py
```

---

## Visualizations

### 1. Customer Churn Distribution
Shows the class balance in our dataset. About 41% of customers in the generated dataset churned, which makes it a realistic imbalanced dataset scenario.

![Churn Distribution](images/churn_distribution.png)

### 2. Churn Rate by Contract Type
Month-to-month contract customers show significantly higher churn rates compared to those on one-year or two-year contracts.

![Churn Rate by Contract Type](images/churn_by_contract.png)

### 3. Tenure Distribution by Churn Status
Customers who churn (1) tend to have a much lower tenure with the company.

![Tenure Distribution](images/tenure_boxplot.png)

### 4. ROC Curves Comparison
Shows the true positive rate vs. false positive rate for the tested classifiers.

![ROC Curves](images/roc_curves.png)

---

## Model Performance Results

| Model | Accuracy | Recall | ROC-AUC |
| :--- | :---: | :---: | :---: |
| **Logistic Regression** | 0.6550 | 0.6220 | **0.7772** |
| **Random Forest** | 0.6850 | 0.6463 | 0.7652 |
| **XGBoost** | 0.6650 | 0.6585 | 0.7384 |

### Conclusion
**Logistic Regression** achieved the best generalizability with the highest ROC-AUC of **0.7772**, making it the recommended baseline model for predicting churn on this dataset.
