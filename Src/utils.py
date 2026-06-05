import logging
import pandas as pd
import os

def setup_logger(name: str) -> logging.Logger:
    """Initialize a standardized logger for the module."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        
        # Console handler
        ch = logging.StreamHandler()
        ch.setFormatter(formatter)
        logger.addHandler(ch)
    return logger

def save_dataframe(df: pd.DataFrame, filepath: str) -> None:
    """Safely save a dataframe to a CSV file."""
    logger = setup_logger(__name__)
    try:
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        df.to_csv(filepath, index=False)
        logger.info(f"Successfully saved data to {filepath}")
    except Exception as e:
        logger.error(f"Failed to save data to {filepath}: {e}")
        raise
