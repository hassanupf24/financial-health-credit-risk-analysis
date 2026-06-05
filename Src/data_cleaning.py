import pandas as pd
import numpy as np
from typing import Tuple

import Src.config as config
import Src.utils as utils

logger = utils.setup_logger(__name__)

def load_users_data(filepath: str) -> pd.DataFrame:
    """Load users dataset from CSV."""
    try:
        logger.info(f"Loading users data from {filepath}")
        df = pd.read_csv(filepath)
        return df
    except Exception as e:
        logger.error(f"Error loading users data: {e}")
        raise

def load_cards_data(filepath: str) -> pd.DataFrame:
    """Load cards dataset from CSV."""
    try:
        logger.info(f"Loading cards data from {filepath}")
        df = pd.read_csv(filepath)
        return df
    except Exception as e:
        logger.error(f"Error loading cards data: {e}")
        raise

def load_transactions_data(filepath: str) -> pd.DataFrame:
    """Load transactions dataset from CSV."""
    try:
        logger.info(f"Loading transactions data from {filepath}")
        df = pd.read_csv(filepath)
        return df
    except Exception as e:
        logger.error(f"Error loading transactions data: {e}")
        raise

def clean_currency(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Remove $ symbols and commas, convert to float."""
    logger.info(f"Cleaning currency columns: {columns}")
    df_cleaned = df.copy()
    for col in columns:
        if col in df_cleaned.columns:
            df_cleaned[col] = (
                df_cleaned[col]
                .astype(str)
                .str.replace('$', '', regex=False)
                .str.replace(',', '', regex=False)
                .astype(float)
            )
        else:
            logger.warning(f"Column {col} not found for currency cleaning.")
    return df_cleaned

def convert_dates(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Convert specified columns to datetime."""
    logger.info(f"Converting columns to datetime: {columns}")
    df_cleaned = df.copy()
    for col in columns:
        if col in df_cleaned.columns:
            df_cleaned[col] = pd.to_datetime(df_cleaned[col], errors='coerce')
        else:
            logger.warning(f"Column {col} not found for datetime conversion.")
    return df_cleaned

def handle_missing_values(df: pd.DataFrame, strategy: dict) -> pd.DataFrame:
    """
    Handle missing values based on the strategy dictionary.
    Keys are column names, values are fill values.
    """
    logger.info("Handling missing values.")
    df_cleaned = df.copy()
    for col, fill_value in strategy.items():
        if col in df_cleaned.columns:
            df_cleaned[col] = df_cleaned[col].fillna(fill_value)
    return df_cleaned

def validate_schema(df: pd.DataFrame, expected_columns: list[str]) -> bool:
    """Validate that the dataframe contains expected columns."""
    missing = [col for col in expected_columns if col not in df.columns]
    if missing:
        logger.error(f"Schema validation failed. Missing columns: {missing}")
        return False
    logger.info("Schema validation passed.")
    return True

def run_data_cleaning_pipeline(
    users_path: str,
    cards_path: str,
    transactions_path: str
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Execute the complete data cleaning pipeline."""
    logger.info("Starting data cleaning pipeline...")
    
    # 1. Load Data
    users = load_users_data(users_path)
    cards = load_cards_data(cards_path)
    transactions = load_transactions_data(transactions_path)
    
    # 2. Clean Users Data
    # Business Logic: Convert monetary string values to float for analysis
    users_currency_cols = ['per_capita_income', 'yearly_income', 'total_debt']
    users = clean_currency(users, users_currency_cols)
    
    # 3. Clean Cards Data
    cards_currency_cols = ['credit_limit']
    cards = clean_currency(cards, cards_currency_cols)
    cards = convert_dates(cards, ['expires', 'acct_open_date'])
    
    # 4. Clean Transactions Data
    trans_currency_cols = ['amount']
    transactions = clean_currency(transactions, trans_currency_cols)
    transactions = convert_dates(transactions, ['date'])
    
    # Business Logic: Online transactions have NaN zip codes. Set them to 0.
    transactions = handle_missing_values(transactions, {'zip': 0.0})
    
    # Ensure ONLINE merchant cities have zip 0
    if 'merchant_city' in transactions.columns and 'zip' in transactions.columns:
        transactions.loc[transactions['merchant_city'] == 'ONLINE', 'zip'] = 0.0
        
    logger.info("Data cleaning pipeline completed successfully.")
    return users, cards, transactions

if __name__ == "__main__":
    try:
        users_clean, cards_clean, trans_clean = run_data_cleaning_pipeline(
            config.USERS_CSV, config.CARDS_CSV, config.TRANS_CSV
        )
        print("Pipeline execution successful. Datasets ready for feature engineering.")
    except Exception as e:
        logger.error(f"Pipeline execution failed: {e}")
