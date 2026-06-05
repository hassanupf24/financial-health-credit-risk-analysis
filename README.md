# Banking 360: Financial Health & Credit Risk Analysis

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange?logo=jupyter&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data_Manipulation-150458?logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-Numerical_Computing-013243?logo=numpy&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit_Learn-Machine_Learning-F7931E?logo=scikit-learn&logoColor=white)
![Data Visualization](https://img.shields.io/badge/Matplotlib%20%7C%20Seaborn%20%7C%20Plotly-Data_Visualization-brightgreen)
![License](https://img.shields.io/badge/License-MIT-green.svg)

## Table of Contents
- [Executive Summary](#executive-summary)
- [Business Problem](#business-problem)
- [Project Objectives](#project-objectives)
- [Dataset Description](#dataset-description)
- [Data Cleaning Process](#data-cleaning-process)
- [Exploratory Data Analysis (EDA) Findings](#exploratory-data-analysis-eda-findings)
- [Feature Engineering](#feature-engineering)
- [Machine Learning Modeling](#machine-learning-modeling)
- [Results](#results)
- [Business Recommendations](#business-recommendations)
- [Future Improvements](#future-improvements)
- [Folder Structure](#folder-structure)
- [Installation Instructions](#installation-instructions)
- [Usage Instructions](#usage-instructions)
- [Reproducibility](#reproducibility)
- [Author](#author)
- [License](#license)

## Executive Summary
This project performs an end-to-end financial health analysis and credit risk assessment utilizing extensive banking datasets. By analyzing customer profiles, card details, and over 13 million transaction records, the project uncovers deep insights into consumer spending behaviors and financial health. Furthermore, a predictive machine learning model was developed to estimate optimal credit limits for customers, balancing risk mitigation with business growth opportunities. 

## Business Problem
In the modern banking sector, accurately assessing credit risk and assigning appropriate credit limits is a fundamental challenge. Overestimating credit limits can lead to high default rates and financial loss, while underestimating them can restrict revenue generation from interest and interchange fees, potentially driving customers to competitors. A robust, data-driven approach to evaluating customer financial health and credit risk is critical for maximizing profitability while minimizing exposure to default.

## Project Objectives
- Perform comprehensive data cleaning and validation across massive, multi-tabular datasets.
- Conduct Exploratory Data Analysis (EDA) to extract meaningful patterns regarding user spending and financial behaviors.
- Engineer impactful features that quantify credit risk and financial stability.
- Build a predictive model to estimate suitable credit limits for bank customers.
- Translate data findings into actionable strategic recommendations for banking stakeholders.

## Dataset Description
The analysis leverages three core datasets containing comprehensive information about the bank's operations:

| Dataset | Record Count | Description |
| :--- | :--- | :--- |
| **Users** | 2,000 | Demographic and profile information of the banking customers. |
| **Cards** | 6,146 | Information regarding the credit/debit cards issued to the users. |
| **Transactions** | 13,305,915 | Highly detailed, granular financial transaction records. |

## Data Cleaning Process
Given the massive scale of the transactions dataset, a rigorous data cleaning and validation pipeline was implemented:
- Handled missing values through logical imputation and selective dropping where appropriate.
- Standardized data types (e.g., date-time parsing, categorical encoding).
- Addressed outliers in transaction amounts and customer balances to prevent skewed analytical results.
- Validated relational integrity between the Users, Cards, and Transactions tables.

## Exploratory Data Analysis (EDA) Findings
Comprehensive EDA and correlation analysis were conducted utilizing Matplotlib, Seaborn, and Plotly to visualize complex multidimensional data. 
- *Note: Specific insights regarding spending seasonality, transaction volumes, and user demographic financial trends were derived here to inform the subsequent modeling phases.*

## Feature Engineering
To prepare the raw data for machine learning, robust feature engineering was performed:
- Aggregated user-level transaction metrics (e.g., average transaction amount, frequency of transactions, total spending).
- Created financial health indicators based on card utilization and payment histories.
- Encoded categorical variables and normalized continuous numerical features to ensure model compatibility and stability.

## Machine Learning Modeling
A machine learning pipeline was established to predict the **Credit Limit** for individual users.

- **Algorithm Used:** Random Forest Regressor
- **Target Variable:** Credit Limit Prediction
- **Features Used:** Engineered metrics from user profiles, card data, and aggregated transaction histories.

## Results
The performance of the Random Forest Regressor model on the test dataset yielded the following metrics:
- **Root Mean Squared Error (RMSE):** 11,303.63
- **R-squared (R²):** 0.1753

**Important Note on Model Performance:**
The current model evaluation metrics (specifically the R² of 0.1753) indicate that the model explains roughly 17.5% of the variance in credit limits. This performance metric suggests that the model **is not yet ready for production deployment** and indicates significant room for improvement. The current iteration serves as a baseline proof-of-concept for the predictive modeling pipeline.

## Business Recommendations
Based on the foundational analysis and the modeling baseline, the following strategic actions are recommended:
1. **Targeted Credit Offerings:** Utilize the behavioral segments identified during EDA to tailor credit products to specific demographic profiles.
2. **Enhanced Risk Monitoring:** Implement tracking on the engineered financial health features to serve as early warning indicators for potential defaults.
3. **Data Collection Enhancements:** The low variance explained by the model suggests that key predictors of credit limit are missing. The business should consider integrating external credit bureau scores, employment history, or income verification data.

## Future Improvements
To advance this project toward production-readiness, future iterations will focus on:
- **Advanced Feature Engineering:** Incorporating rolling window aggregates and more complex behavioral features over time.
- **Model Experimentation:** Testing advanced gradient boosting algorithms (e.g., XGBoost, LightGBM) and neural networks.
- **Hyperparameter Tuning:** Conducting extensive grid/random searches to optimize the Random Forest or subsequent models.
- **External Data Integration:** Sourcing additional financial indicators (e.g., credit scores, income) to improve model predictive power.

## Folder Structure
```text
financial-health-credit-risk-analysis/
│
├── data/
│   ├── raw/             # Original immutable datasets
│   └── processed/       # Cleaned datasets ready for analysis
│
├── notebooks/           # Jupyter notebooks for EDA and Modeling
│   ├── 01_data_cleaning.ipynb
│   ├── 02_eda.ipynb
│   └── 03_modeling.ipynb
│
├── src/                 # Reusable Python scripts and modules
│   ├── data_processing.py
│   ├── feature_engineering.py
│   └── model_training.py
│
├── README.md            # Project documentation
├── requirements.txt     # Python dependencies
└── .gitignore
```

## Installation Instructions
To set up the project environment locally:

1. Clone the repository:
   ```bash
   git clone https://github.com/hassanupf24/financial-health-credit-risk-analysis.git
   cd financial-health-credit-risk-analysis
   ```

2. Create and activate a virtual environment (optional but recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage Instructions
1. Ensure the raw datasets (`users.csv`, `cards.csv`, `transactions.csv`) are placed within the `data/raw/` directory.
2. Execute the Jupyter notebooks in sequential order located in the `notebooks/` folder to reproduce the data cleaning, EDA, and model training processes.
3. Alternatively, utilize the Python modules in the `src/` directory for automated pipeline execution.

## Reproducibility
The analysis and model results can be fully reproduced by following the installation and usage instructions above. The `requirements.txt` file strictly defines the package versions utilized during development to ensure environment consistency. A random seed is set within the modeling scripts to guarantee consistent train/test splits and model initialization.

## Author

**Hassan Gasim**
*Data Analyst*

- **Email:** [Hassan.gasim.data@gmail.com](mailto:Hassan.gasim.data@gmail.com) | [hassanupf2@gmail.com](mailto:hassanupf2@gmail.com)
- **LinkedIn:** [Hassan Gasim](https://www.linkedin.com/in/hassan-gasim-b05377108)
- **GitHub:** [hassanupf24](https://github.com/hassanupf24)
- **Kaggle:** [hassangasem](https://kaggle.com/hassangasem)

## License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
