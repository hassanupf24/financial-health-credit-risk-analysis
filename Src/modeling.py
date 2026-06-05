import pandas as pd
import numpy as np
import joblib
from typing import Tuple, List, Dict, Any
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

import Src.config as config
import Src.utils as utils

logger = utils.setup_logger(__name__)

def prepare_model_data(df: pd.DataFrame, features: List[str], target: str) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Extract feature matrix X and target vector y from the dataframe.
    Drops any rows with missing values in the target or features.
    """
    logger.info("Preparing model data (X, y).")
    df_clean = df.dropna(subset=features + [target])
    X = df_clean[features]
    y = df_clean[target]
    logger.info(f"Data shape after dropping NaNs: X={X.shape}, y={y.shape}")
    return X, y

def split_data(X: pd.DataFrame, y: pd.Series, test_size: float = config.TEST_SIZE, random_state: int = config.RANDOM_STATE) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split data into training and testing sets."""
    logger.info(f"Splitting data with test_size={test_size}")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    return X_train, X_test, y_train, y_test

def train_random_forest(X_train: pd.DataFrame, y_train: pd.Series, **kwargs) -> RandomForestRegressor:
    """Train a RandomForestRegressor model."""
    logger.info("Training RandomForestRegressor model...")
    rf_model = RandomForestRegressor(random_state=config.RANDOM_STATE, **kwargs)
    rf_model.fit(X_train, y_train)
    logger.info("Model training completed.")
    return rf_model

def evaluate_model(y_true: pd.Series, y_pred: np.ndarray) -> Dict[str, float]:
    """Calculate and log evaluation metrics: RMSE, MAE, R²."""
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    
    metrics = {
        'RMSE': rmse,
        'MAE': mae,
        'R2': r2
    }
    logger.info(f"Model Evaluation Metrics: {metrics}")
    return metrics

def calculate_feature_importance(model: RandomForestRegressor, feature_names: List[str]) -> pd.DataFrame:
    """Extract and sort feature importances from a tree-based model."""
    logger.info("Calculating feature importances.")
    importances = model.feature_importances_
    df_imp = pd.DataFrame({
        'Feature': feature_names,
        'Importance': importances
    }).sort_values(by='Importance', ascending=False).reset_index(drop=True)
    return df_imp

def save_model(model: Any, filepath: str) -> None:
    """Save the trained model to disk using joblib."""
    logger.info(f"Saving model to {filepath}")
    joblib.dump(model, filepath)

def load_model(filepath: str) -> Any:
    """Load a trained model from disk."""
    logger.info(f"Loading model from {filepath}")
    return joblib.load(filepath)

def predict_credit_limit(model: Any, X: pd.DataFrame) -> np.ndarray:
    """Generate predictions using the loaded model."""
    logger.info("Generating predictions.")
    return model.predict(X)

def run_model_pipeline(data_path: str, model_save_path: str) -> None:
    """Execute the end-to-end modeling pipeline."""
    logger.info("Starting model pipeline...")
    
    try:
        # Load processed data
        df = pd.read_csv(data_path)
    except Exception as e:
        logger.error(f"Failed to load data for modeling: {e}")
        return
        
    X, y = prepare_model_data(df, config.MODEL_FEATURES, config.TARGET_VARIABLE)
    
    if X.empty:
        logger.error("Dataset is empty after dropping missing values. Cannot proceed.")
        return
        
    X_train, X_test, y_train, y_test = split_data(X, y)
    
    # Train
    model = train_random_forest(X_train, y_train, n_estimators=config.N_ESTIMATORS)
    
    # Evaluate
    predictions = predict_credit_limit(model, X_test)
    evaluate_model(y_test, predictions)
    
    # Feature Importance
    importance_df = calculate_feature_importance(model, config.MODEL_FEATURES)
    logger.info(f"Top 3 important features:\n{importance_df.head(3)}")
    
    # Save
    save_model(model, model_save_path)
    logger.info("Model pipeline completed successfully.")

if __name__ == "__main__":
    try:
        run_model_pipeline(config.MODELING_DATA_CSV, config.MODEL_OUT_PATH)
    except Exception as e:
        logger.error(f"Execution failed: {e}")
    pass
