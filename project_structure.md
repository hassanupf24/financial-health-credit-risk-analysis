# Project Structure & Architecture

This document outlines the organization, data flow, and technical architecture of the **Banking 360: Financial Health & Credit Risk Analysis** project. The structure follows enterprise data science best practices for reproducibility, scalability, and clarity.

## Directory Structure

```text
financial-health-credit-risk-analysis/
│
├── data/                       # Contains all data resources
│   ├── raw/                    # Immutable raw datasets (Users, Cards, Transactions)
│   └── processed/              # Cleaned, transformed datasets ready for modeling
│
├── notebooks/                  # Interactive environment for exploration
│   └── Financial_Health_Analysis.ipynb  # Primary notebook containing EDA, baseline modeling, and insights
│
├── src/                        # Production-ready source code
│   ├── data_cleaning.py        # Scripts for handling missing values, outliers, and data types
│   ├── feature_engineering.py  # Scripts for generating behavioral and financial health metrics
│   ├── modeling.py             # Machine learning model training, hyperparameter tuning, and evaluation
│   └── visualization.py        # Reusable plotting functions for standardized reporting
│
├── reports/                    # Generated analysis reports and visuals
│   ├── figures/                # Exported PNG/PDF plots from EDA and model evaluation
│   └── final_report.pdf        # Comprehensive executive summary and technical report
│
├── README.md                   # High-level project overview, results, and setup instructions
├── requirements.txt            # Python dependencies with pinned versions
├── .gitignore                  # Specifications for untracked files and folders
├── LICENSE                     # Open source license (MIT)
└── project_structure.md        # Detailed documentation of project architecture (this file)
```

## Project Workflow & Data Flow

The project follows a linear, reproducible pipeline from raw data ingestion to final model evaluation:

1. **Ingestion (`data/raw/`)**: Raw CSV files (users, cards, transactions) are placed in the immutable `data/raw/` directory.
2. **Preprocessing (`src/data_cleaning.py`)**: Raw data is loaded, cleaned (handling nulls, standardizing types), validated, and merged.
3. **Feature Engineering (`src/feature_engineering.py`)**: Cleaned data is transformed to extract meaningful behavioral features (e.g., spending velocity, credit utilization). The resulting dataset is saved to `data/processed/`.
4. **Exploration & Analysis (`notebooks/Financial_Health_Analysis.ipynb`)**: Processed data is analyzed interactively to uncover trends, correlations, and business insights.
5. **Modeling (`src/modeling.py`)**: Machine learning models (e.g., Random Forest Regressor) are trained on the processed data to predict credit limits. Models are evaluated using metrics like RMSE and R².
6. **Reporting (`src/visualization.py` -> `reports/`)**: Model metrics and EDA insights are visualized and exported to `reports/figures/` for inclusion in the `final_report.pdf` and `README.md`.

## Reproducibility Strategy

To ensure seamless reproducibility across different environments:
- **Environment Isolation**: All dependencies are strictly version-controlled in `requirements.txt`.
- **Immutable Raw Data**: Scripts only read from `data/raw/` and write to `data/processed/`, ensuring the original data is never accidentally modified.
- **Modular Codebase**: Core logic is abstracted into the `src/` directory, allowing both Jupyter notebooks and automated pipelines to use the exact same functions.
- **Random Seeds**: Global random seeds are set in all modeling and data splitting functions to guarantee deterministic outputs.

## Extensibility & Future Modules

The modular architecture is designed to accommodate future enhancements seamlessly:

### Future Fraud Detection Modules
Future anomaly detection or fraud classification models should be integrated as follows:
- **Source Code**: Add `src/fraud_detection.py` for specialized anomaly detection algorithms (e.g., Isolation Forest, Autoencoders).
- **Notebooks**: Create `notebooks/Fraud_Detection_Analysis.ipynb` for exploratory fraud pattern analysis.

### Future Customer Segmentation Modules
Future unsupervised learning tasks for clustering customers based on behavior:
- **Source Code**: Add `src/segmentation.py` for clustering algorithms (e.g., K-Means, DBSCAN) and profile generation.
- **Notebooks**: Create `notebooks/Customer_Segmentation.ipynb` to visualize clusters and derive marketing personas.

## Deployment-Ready Structure

While this repository is currently an analytical portfolio project, the structure is designed with deployment readiness in mind:
- **Pipeline Integration**: The scripts in `src/` can be easily orchestrated using tools like Apache Airflow or Prefect.
- **API Preparation**: A `api/` directory (e.g., using FastAPI or Flask) can be introduced alongside `src/` to serve the `modeling.py` predictive capabilities as a REST endpoint without restructuring the core logic.
