import os

# ==========================================
# Paths Configuration
# ==========================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
RAW_DATA_DIR = os.path.join(DATA_DIR, "raw")
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, "processed")

REPORTS_DIR = os.path.join(BASE_DIR, "reports")
FIGURES_DIR = os.path.join(REPORTS_DIR, "figures")

MODELS_DIR = os.path.join(BASE_DIR, "models")

# Input files
USERS_CSV = os.path.join(RAW_DATA_DIR, "users_data.csv")
CARDS_CSV = os.path.join(RAW_DATA_DIR, "cards_data.csv")
TRANS_CSV = os.path.join(RAW_DATA_DIR, "transactions_data.csv")

# Processed files
MODELING_DATA_CSV = os.path.join(PROCESSED_DATA_DIR, "modeling_data.csv")
MODEL_OUT_PATH = os.path.join(MODELS_DIR, "random_forest_regressor.joblib")

# ==========================================
# Modeling Configuration
# ==========================================
TARGET_VARIABLE = 'credit_limit'
MODEL_FEATURES = [
    'yearly_income',
    'total_debt',
    'credit_score',
    'current_age',
    'DTI_Ratio',
    'num_credit_cards'
]
TEST_SIZE = 0.2
RANDOM_STATE = 42
N_ESTIMATORS = 100

# Future models placeholder
FUTURE_MODELS = {
    "XGBoost": "xgboost.XGBRegressor",
    "LightGBM": "lightgbm.LGBMRegressor",
    "CatBoost": "catboost.CatBoostRegressor"
}
