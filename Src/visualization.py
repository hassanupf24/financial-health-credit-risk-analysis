import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go

import Src.config as config
import Src.utils as utils

logger = utils.setup_logger(__name__)

# Global visualization settings
sns.set_theme(style="whitegrid")
plt.rcParams.update({
    'figure.figsize': (10, 6),
    'axes.titlesize': 16,
    'axes.labelsize': 14,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12
})

def save_figure(fig, filename: str, output_dir: str = config.FIGURES_DIR) -> None:
    """
    Save matplotlib or plotly figure to disk.
    Handles PNG and HTML formats automatically based on extension.
    """
    os.makedirs(output_dir, exist_ok=True)
    filepath = os.path.join(output_dir, filename)
    
    try:
        if isinstance(fig, (go.Figure, px.line.__class__)):  # Basic plotly type check
            if filename.endswith('.html'):
                fig.write_html(filepath)
            else:
                fig.write_image(filepath)
        else:
            fig.savefig(filepath, bbox_inches='tight', dpi=300)
            plt.close(fig)
        logger.info(f"Successfully saved figure: {filepath}")
    except Exception as e:
        logger.error(f"Failed to save figure {filename}: {e}")

def plot_income_distribution(df: pd.DataFrame, income_col: str) -> None:
    """Plot and save the distribution of yearly income."""
    logger.info("Generating income distribution plot.")
    fig, ax = plt.subplots()
    sns.histplot(data=df, x=income_col, kde=True, color='forestgreen', ax=ax)
    ax.set_title('Distribution of Yearly Income')
    ax.set_xlabel('Income ($)')
    ax.set_ylabel('Frequency')
    
    save_figure(fig, '01_income_distribution.png')

def plot_debt_distribution(df: pd.DataFrame, debt_col: str) -> None:
    """Plot and save the distribution of total debt."""
    logger.info("Generating debt distribution plot.")
    fig, ax = plt.subplots()
    sns.histplot(data=df, x=debt_col, kde=True, color='firebrick', ax=ax)
    ax.set_title('Distribution of Total Debt')
    ax.set_xlabel('Debt ($)')
    ax.set_ylabel('Frequency')
    
    save_figure(fig, '02_debt_distribution.png')

def plot_transaction_volume(df: pd.DataFrame, date_col: str) -> None:
    """
    Plot interactive monthly transaction volume using Plotly.
    Expects date_col to be of datetime type.
    """
    logger.info("Generating monthly transaction volume plot.")
    df_vol = df.copy()
    df_vol['YearMonth'] = df_vol[date_col].dt.to_period('M').astype(str)
    monthly_counts = df_vol.groupby('YearMonth').size().reset_index(name='Transaction_Volume')
    
    fig = px.line(
        monthly_counts, 
        x='YearMonth', 
        y='Transaction_Volume',
        title='Monthly Transaction Volume',
        markers=True,
        labels={'YearMonth': 'Month', 'Transaction_Volume': 'Total Transactions'}
    )
    fig.update_layout(template="plotly_white")
    
    save_figure(fig, '03_monthly_transaction_volume.html')
    # Also save as PNG for README
    save_figure(fig, '03_monthly_transaction_volume.png')

def plot_correlation_matrix(df: pd.DataFrame, columns: list[str]) -> None:
    """Plot and save a correlation heatmap for specified numeric columns."""
    logger.info("Generating correlation matrix plot.")
    corr = df[columns].corr()
    
    fig, ax = plt.subplots(figsize=(12, 8))
    sns.heatmap(
        corr, 
        annot=True, 
        fmt=".2f", 
        cmap="coolwarm", 
        square=True, 
        cbar_kws={"shrink": .8},
        ax=ax
    )
    ax.set_title('Feature Correlation Matrix')
    
    save_figure(fig, '04_correlation_matrix.png')

def plot_feature_importance(df_importance: pd.DataFrame) -> None:
    """
    Plot and save feature importances.
    df_importance must have 'Feature' and 'Importance' columns.
    """
    logger.info("Generating feature importance plot.")
    fig, ax = plt.subplots()
    sns.barplot(
        data=df_importance, 
        x='Importance', 
        y='Feature', 
        palette='viridis',
        ax=ax
    )
    ax.set_title('Random Forest Feature Importance')
    ax.set_xlabel('Importance Score')
    ax.set_ylabel('Features')
    
    save_figure(fig, '05_feature_importance.png')

def generate_all_visualizations(
    users_df: pd.DataFrame, 
    transactions_df: pd.DataFrame, 
    feature_importance_df: pd.DataFrame
) -> None:
    """Execute the visualization pipeline."""
    logger.info("Starting visualization generation pipeline...")
    
    if not users_df.empty:
        if 'yearly_income' in users_df.columns:
            plot_income_distribution(users_df, 'yearly_income')
        if 'total_debt' in users_df.columns:
            plot_debt_distribution(users_df, 'total_debt')
            
        numeric_cols = users_df.select_dtypes(include=[np.number]).columns.tolist()
        if len(numeric_cols) > 1:
            plot_correlation_matrix(users_df, numeric_cols)
            
    if not transactions_df.empty and 'date' in transactions_df.columns:
        plot_transaction_volume(transactions_df, 'date')
        
    if not feature_importance_df.empty:
        plot_feature_importance(feature_importance_df)
        
    logger.info("Visualization pipeline completed successfully.")

if __name__ == "__main__":
    # Example mock usage
    # users_mock = pd.DataFrame({'yearly_income': np.random.normal(50000, 15000, 100), 'total_debt': np.random.normal(20000, 5000, 100)})
    # trans_mock = pd.DataFrame({'date': pd.date_range(start='1/1/2020', periods=100, freq='D')})
    # imp_mock = pd.DataFrame({'Feature': ['yearly_income', 'total_debt'], 'Importance': [0.6, 0.4]})
    # generate_all_visualizations(users_mock, trans_mock, imp_mock)
    pass
