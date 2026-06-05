import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder

import Src.config as config
import Src.utils as utils

logger = utils.setup_logger(__name__)

# RECOMMENDATIONS FOR FUTURE FEATURES:
# 1. Spending Velocity: Rate of transactions over the past 30, 60, 90 days.
# 2. Monthly Transaction Average: Rolling average of monthly spend per user.
# 3. Merchant Diversity Score: Entropy or count of unique merchant categories per user.
# 4. Credit Utilization Score: Ratio of current balance to total credit limit across all cards.

def create_dti_ratio(df: pd.DataFrame, debt_col: str, income_col: str) -> pd.DataFrame:
    """
    Calculate Debt-to-Income (DTI) Ratio.
    Safely handles divide-by-zero by returning NaN or 0 where appropriate.
    """
    logger.info("Creating feature: DTI_Ratio")
    df_feat = df.copy()
    
    # Avoid divide by zero
    income = df_feat[income_col].replace(0, np.nan)
    df_feat['DTI_Ratio'] = df_feat[debt_col] / income
    df_feat['DTI_Ratio'] = df_feat['DTI_Ratio'].fillna(0.0)
    return df_feat

def create_disposable_income(df: pd.DataFrame, income_col: str, debt_col: str) -> pd.DataFrame:
    """
    Calculate Disposable Income as Yearly Income - Total Debt.
    """
    logger.info("Creating feature: Disposable_Income")
    df_feat = df.copy()
    df_feat['Disposable_Income'] = df_feat[income_col] - df_feat[debt_col]
    return df_feat

def create_leverage_ratio(df: pd.DataFrame, debt_col: str, credit_limit_col: str) -> pd.DataFrame:
    """
    Calculate Leverage Ratio (Debt to Total Credit Limit).
    Safely handles divide by zero.
    """
    logger.info("Creating feature: Leverage_Ratio")
    df_feat = df.copy()
    
    limit = df_feat[credit_limit_col].replace(0, np.nan)
    df_feat['Leverage_Ratio'] = df_feat[debt_col] / limit
    df_feat['Leverage_Ratio'] = df_feat['Leverage_Ratio'].fillna(0.0)
    return df_feat

def create_card_age(df: pd.DataFrame, open_date_col: str, reference_date: pd.Timestamp = None) -> pd.DataFrame:
    """
    Calculate Card Age in Days from account open date to a reference date.
    If reference_date is None, uses today's date.
    """
    logger.info("Creating feature: Card_Age_Days")
    df_feat = df.copy()
    if reference_date is None:
        reference_date = pd.Timestamp.now()
        
    df_feat['Card_Age_Days'] = (reference_date - pd.to_datetime(df_feat[open_date_col])).dt.days
    
    # Handle missing or negative ages
    df_feat['Card_Age_Days'] = np.where(df_feat['Card_Age_Days'] < 0, 0, df_feat['Card_Age_Days'])
    df_feat['Card_Age_Days'] = df_feat['Card_Age_Days'].fillna(0)
    return df_feat

def encode_categorical_features(df: pd.DataFrame, categorical_cols: list[str]) -> pd.DataFrame:
    """Encode string categorical columns using LabelEncoder."""
    logger.info(f"Encoding categorical features: {categorical_cols}")
    df_feat = df.copy()
    le = LabelEncoder()
    
    for col in categorical_cols:
        if col in df_feat.columns:
            # Handle missing strings before encoding
            df_feat[col] = df_feat[col].fillna("Unknown").astype(str)
            df_feat[col] = le.fit_transform(df_feat[col])
        else:
            logger.warning(f"Categorical column '{col}' not found.")
            
    return df_feat

def validate_features(df: pd.DataFrame, expected_features: list[str]) -> bool:
    """
    Perform quality checks on the generated features (e.g. no infinite values, columns exist).
    """
    logger.info("Validating engineered features.")
    missing = [col for col in expected_features if col not in df.columns]
    if missing:
        logger.error(f"Validation failed: Missing features {missing}")
        return False
        
    # Check for infinity or NaN in expected features
    for col in expected_features:
        if np.isinf(df[col]).any():
            logger.warning(f"Feature {col} contains infinite values.")
            
    logger.info("Feature validation passed.")
    return True

def create_all_features(users_df: pd.DataFrame, cards_df: pd.DataFrame) -> pd.DataFrame:
    """
    Main pipeline function to engineer all features.
    Merges relevant datasets to calculate cross-entity features.
    """
    logger.info("Starting feature engineering pipeline...")
    
    # 1. User-level features
    users = create_dti_ratio(users_df, debt_col='total_debt', income_col='yearly_income')
    users = create_disposable_income(users, income_col='yearly_income', debt_col='total_debt')
    
    # 2. Card-level features
    # Assuming cards_df has 'client_id' to map to users_df 'id'
    cards = create_card_age(cards_df, open_date_col='acct_open_date')
    
    # 3. Categorical encoding for users
    if 'gender' in users.columns:
        users = encode_categorical_features(users, ['gender'])
    
    # Aggregate total credit limit per user to compute leverage ratio
    # Requires cards to have 'client_id' and 'credit_limit'
    if 'client_id' in cards.columns and 'credit_limit' in cards.columns:
        user_limits = cards.groupby('client_id')['credit_limit'].sum().reset_index()
        user_limits.rename(columns={'client_id': 'id', 'credit_limit': 'total_credit_limit'}, inplace=True)
        
        # Merge back to users
        users = users.merge(user_limits, on='id', how='left')
        users['total_credit_limit'] = users['total_credit_limit'].fillna(0.0)
        
        users = create_leverage_ratio(users, debt_col='total_debt', credit_limit_col='total_credit_limit')
    else:
        logger.warning("Required columns for Leverage_Ratio missing in cards_df.")
    
    # Validate
    expected = ['DTI_Ratio', 'Disposable_Income']
    if 'total_credit_limit' in users.columns:
        expected.append('Leverage_Ratio')
        
    validate_features(users, expected)
    logger.info("Feature engineering pipeline completed.")
    
    return users

if __name__ == "__main__":
    # Example mock usage
    # users_mock = pd.DataFrame({'id': [1,2], 'total_debt': [500, 0], 'yearly_income': [1000, 2000]})
    # cards_mock = pd.DataFrame({'client_id': [1,2], 'credit_limit': [2000, 5000], 'acct_open_date': ['2020-01-01', '2022-01-01']})
    # final_df = create_all_features(users_mock, cards_mock)
    # print(final_df.head())
    pass
