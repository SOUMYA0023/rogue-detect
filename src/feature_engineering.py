"""
Feature Engineering Module
Handles feature selection, normalization, and transformation.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.feature_selection import VarianceThreshold
from typing import Tuple, Optional
import logging
import yaml
import os

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FeatureEngineer:
    """Handles feature engineering for network traffic data."""
    
    def __init__(self, config_path: str = "config.yaml"):
        """Initialize feature engineer with configuration."""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.remove_categorical = self.config['features']['remove_categorical']
        self.normalization = self.config['features']['normalization']
        self.feature_selection = self.config['features']['feature_selection']
        self.correlation_threshold = self.config['features']['correlation_threshold']
        
        self.scaler = None
        self.selected_features = None
        self.feature_names = None
    
    def remove_categorical_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Remove categorical/non-numeric features.
        
        Args:
            df: DataFrame with mixed types
        
        Returns:
            DataFrame with only numeric features
        """
        if not self.remove_categorical:
            return df
        
        logger.info("Removing categorical features...")
        
        # Identify numeric columns
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        
        # Remove label columns if present
        label_keywords = ['label', 'class', 'attack', 'category']
        numeric_cols = [col for col in numeric_cols 
                       if not any(keyword in col.lower() for keyword in label_keywords)]
        
        df_numeric = df[numeric_cols].copy()
        
        logger.info(f"Selected {len(numeric_cols)} numeric features")
        return df_numeric
    
    def remove_low_variance_features(self, df: pd.DataFrame, threshold: float = 0.0) -> pd.DataFrame:
        """
        Remove features with low variance.
        
        Args:
            df: DataFrame
            threshold: Variance threshold
        
        Returns:
            DataFrame with low variance features removed
        """
        if not self.feature_selection:
            return df
        
        logger.info("Removing low variance features...")
        
        selector = VarianceThreshold(threshold=threshold)
        df_selected = pd.DataFrame(
            selector.fit_transform(df),
            columns=df.columns[selector.get_support()],
            index=df.index
        )
        
        removed = len(df.columns) - len(df_selected.columns)
        logger.info(f"Removed {removed} low variance features")
        
        return df_selected
    
    def remove_highly_correlated_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Remove highly correlated features.
        
        Args:
            df: DataFrame
        
        Returns:
            DataFrame with correlated features removed
        """
        if not self.feature_selection:
            return df
        
        logger.info("Removing highly correlated features...")
        
        # Calculate correlation matrix
        corr_matrix = df.corr().abs()
        
        # Find pairs of highly correlated features
        upper_triangle = corr_matrix.where(
            np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
        )
        
        # Find features to drop
        to_drop = [column for column in upper_triangle.columns 
                  if any(upper_triangle[column] > self.correlation_threshold)]
        
        df_reduced = df.drop(columns=to_drop)
        
        logger.info(f"Removed {len(to_drop)} highly correlated features")
        return df_reduced
    
    def normalize_features(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """
        Normalize features using specified method.
        
        Args:
            df: DataFrame to normalize
            fit: Whether to fit the scaler (True for training, False for test)
        
        Returns:
            Normalized DataFrame
        """
        logger.info(f"Normalizing features using {self.normalization} scaling...")
        
        if fit:
            if self.normalization == "standard":
                self.scaler = StandardScaler()
            elif self.normalization == "minmax":
                self.scaler = MinMaxScaler()
            elif self.normalization == "robust":
                self.scaler = RobustScaler()
            else:
                logger.warning(f"Unknown normalization method: {self.normalization}. Using StandardScaler.")
                self.scaler = StandardScaler()
            
            df_normalized = pd.DataFrame(
                self.scaler.fit_transform(df),
                columns=df.columns,
                index=df.index
            )
        else:
            if self.scaler is None:
                raise ValueError("Scaler not fitted. Call with fit=True first.")
            
            df_normalized = pd.DataFrame(
                self.scaler.transform(df),
                columns=df.columns,
                index=df.index
            )
        
        return df_normalized
    
    def process_features(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """
        Complete feature engineering pipeline.
        
        Args:
            df: Raw DataFrame
            fit: Whether to fit transformers (True for training, False for test)
        
        Returns:
            Processed DataFrame
        """
        logger.info("Starting feature engineering pipeline...")
        
        # Remove categorical features
        df_processed = self.remove_categorical_features(df)
        
        # Store feature names
        if fit:
            self.feature_names = df_processed.columns.tolist()
        
        # Remove low variance features
        df_processed = self.remove_low_variance_features(df_processed)
        
        # Remove highly correlated features
        if fit:
            df_processed = self.remove_highly_correlated_features(df_processed)
            self.selected_features = df_processed.columns.tolist()
        else:
            # For test data, only keep features that were selected during training
            if self.selected_features is not None:
                missing_features = set(self.selected_features) - set(df_processed.columns)
                if missing_features:
                    logger.warning(f"Missing features in test data: {missing_features}")
                    # Add missing features with zeros
                    for feat in missing_features:
                        df_processed[feat] = 0
                
                df_processed = df_processed[self.selected_features]
        
        # Normalize features
        df_processed = self.normalize_features(df_processed, fit=fit)
        
        logger.info(f"Final feature count: {len(df_processed.columns)}")
        return df_processed
    
    def get_feature_count(self) -> int:
        """Get the number of features after processing."""
        if self.selected_features is not None:
            return len(self.selected_features)
        return 0


def main():
    """Main function for standalone execution."""
    from data_preprocessing import DataPreprocessor
    
    # Load and preprocess data
    preprocessor = DataPreprocessor()
    df = preprocessor.load_data()
    df_clean = preprocessor.clean_data(df)
    
    # Separate normal data for training
    normal_df, _ = preprocessor.separate_normal_anomalous(df_clean)
    
    # Feature engineering
    engineer = FeatureEngineer()
    df_processed = engineer.process_features(normal_df, fit=True)
    
    print(f"Processed data shape: {df_processed.shape}")
    print(f"Feature names: {engineer.selected_features[:10]}..." if engineer.selected_features else "None")


if __name__ == "__main__":
    main()

