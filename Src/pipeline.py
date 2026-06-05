"""
Master execution script for the Banking 360 project.
Orchestrates data cleaning, feature engineering, modeling, and visualization.
"""
import pandas as pd

import Src.config as config
import Src.utils as utils
from Src.data_cleaning import run_data_cleaning_pipeline
from Src.feature_engineering import create_all_features
from Src.visualization import generate_all_visualizations
from Src.modeling import run_model_pipeline

logger = utils.setup_logger(__name__)

def main():
    logger.info("Starting Banking 360 Full Execution Pipeline")
    
    try:
        # 1. Data Cleaning
        users_clean, cards_clean, trans_clean = run_data_cleaning_pipeline(
            config.USERS_CSV, config.CARDS_CSV, config.TRANS_CSV
        )
        
        # 2. Feature Engineering
        features_df = create_all_features(users_clean, cards_clean)
        
        # Save the engineered dataset for modeling
        utils.save_dataframe(features_df, config.MODELING_DATA_CSV)
        
        # 3. Modeling
        run_model_pipeline(config.MODELING_DATA_CSV, config.MODEL_OUT_PATH)
        
        # 4. Visualization
        # Generate basic EDA visuals. In a real system, the feature importance DataFrame 
        # would be returned from run_model_pipeline to pass here.
        generate_all_visualizations(features_df, trans_clean, pd.DataFrame())
        
        logger.info("Pipeline execution completed successfully.")
    except Exception as e:
        logger.error(f"Pipeline failed: {e}")

if __name__ == "__main__":
    main()
