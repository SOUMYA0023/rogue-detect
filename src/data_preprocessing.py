"""
Data Preprocessing Module
Handles loading, cleaning, and initial processing of network traffic data.
"""

import pandas as pd
import numpy as np
import os
import yaml
from pathlib import Path
from typing import Tuple, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataPreprocessor:
    """Handles data loading and preprocessing for network traffic datasets."""
    
    def __init__(self, config_path: str = "config.yaml"):
        """Initialize preprocessor with configuration."""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.raw_data_path = self.config['data']['raw_data_path']
        self.processed_data_path = self.config['data']['processed_data_path']
        self.normal_label = self.config['data']['normal_class_label']
        self.handle_missing = self.config['features']['handle_missing']
        
        # Create processed data directory if it doesn't exist
        Path(self.processed_data_path).mkdir(parents=True, exist_ok=True)
    
    def load_data(self, file_path: Optional[str] = None) -> pd.DataFrame:
        """
        Load network traffic data from file.
        
        Args:
            file_path: Path to data file. If None, searches in raw_data_path.
        
        Returns:
            Loaded DataFrame
        """
        if file_path is None:
            # Look for common dataset file names
            possible_files = [
                'Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv',
                'Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv',
                'Friday-WorkingHours-Morning.pcap_ISCX.csv',
                'Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv',
                'Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv',
                'Tuesday-WorkingHours.pcap_ISCX.csv',
                'Wednesday-workingHours.pcap_ISCX.csv',
                'UNSW_NB15_training-set.csv',
                'UNSW_NB15_testing-set.csv',
                'KDDTrain+.txt',
                'KDDTest+.txt'
            ]
            
            file_path = None
            for f in possible_files:
                full_path = os.path.join(self.raw_data_path, f)
                if os.path.exists(full_path):
                    file_path = full_path
                    break
            
            if file_path is None:
                # Try to find any CSV file
                csv_files = list(Path(self.raw_data_path).glob('*.csv'))
                if csv_files:
                    file_path = str(csv_files[0])
                else:
                    raise FileNotFoundError(
                        f"No data file found in {self.raw_data_path}. "
                        "Please download a dataset (CICIDS2017, UNSW-NB15, or NSL-KDD) "
                        "and place it in the data/raw directory."
                    )
        
        logger.info(f"Loading data from: {file_path}")
        
        # Handle different file formats
        if file_path.endswith('.csv'):
            # Try different encodings and separators
            try:
                df = pd.read_csv(file_path, encoding='utf-8')
            except UnicodeDecodeError:
                df = pd.read_csv(file_path, encoding='latin-1')
        else:
            # For NSL-KDD text files
            columns = [
                'duration', 'protocol_type', 'service', 'flag', 'src_bytes',
                'dst_bytes', 'land', 'wrong_fragment', 'urgent', 'hot',
                'num_failed_logins', 'logged_in', 'num_compromised', 'root_shell',
                'su_attempted', 'num_root', 'num_file_creations', 'num_shells',
                'num_access_files', 'num_outbound_cmds', 'is_host_login',
                'is_guest_login', 'count', 'srv_count', 'serror_rate',
                'srv_serror_rate', 'rerror_rate', 'srv_rerror_rate',
                'same_srv_rate', 'diff_srv_rate', 'srv_diff_host_rate',
                'dst_host_count', 'dst_host_srv_count', 'dst_host_same_srv_rate',
                'dst_host_diff_srv_rate', 'dst_host_same_src_port_rate',
                'dst_host_srv_diff_host_rate', 'dst_host_serror_rate',
                'dst_host_srv_serror_rate', 'dst_host_rerror_rate',
                'dst_host_srv_rerror_rate', 'attack_type', 'difficulty_level'
            ]
            df = pd.read_csv(file_path, names=columns)
        
        logger.info(f"Loaded {len(df)} samples with {len(df.columns)} features")
        return df
    
    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean the dataset by handling missing values and duplicates.
        
        Args:
            df: Raw DataFrame
        
        Returns:
            Cleaned DataFrame
        """
        logger.info("Cleaning data...")
        
        initial_shape = df.shape
        
        # Remove duplicates
        df = df.drop_duplicates()
        logger.info(f"Removed {initial_shape[0] - df.shape[0]} duplicate rows")
        
        # Handle missing values
        missing_count = df.isnull().sum().sum()
        if missing_count > 0:
            logger.info(f"Found {missing_count} missing values")
            
            if self.handle_missing == "drop":
                df = df.dropna()
            elif self.handle_missing == "mean":
                numeric_cols = df.select_dtypes(include=[np.number]).columns
                df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].mean())
            elif self.handle_missing == "median":
                numeric_cols = df.select_dtypes(include=[np.number]).columns
                df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())
        
        # Remove infinite values
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        df = df.replace([np.inf, -np.inf], np.nan)
        df = df.dropna()
        
        logger.info(f"Final dataset shape: {df.shape}")
        return df
    
    def identify_label_column(self, df: pd.DataFrame) -> str:
        """
        Identify the label column in the dataset.
        
        Args:
            df: DataFrame
        
        Returns:
            Name of label column
        """
        # Common label column names
        possible_labels = [
            'Label', 'label', 'Label.1', 'Class', 'class',
            'attack_type', 'Attack', 'attack', 'category'
        ]
        
        for col in possible_labels:
            if col in df.columns:
                return col
        
        # If not found, check last column (common in some datasets)
        return df.columns[-1]
    
    def separate_normal_anomalous(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Separate normal and anomalous traffic based on labels.
        
        Args:
            df: DataFrame with labels
        
        Returns:
            Tuple of (normal_df, anomalous_df)
        """
        label_col = self.identify_label_column(df)
        logger.info(f"Using label column: {label_col}")
        
        # Normalize label values for comparison
        labels = df[label_col].astype(str).str.upper().str.strip()
        normal_mask = labels == self.normal_label.upper()
        
        normal_df = df[normal_mask].copy()
        anomalous_df = df[~normal_mask].copy()
        
        logger.info(f"Normal samples: {len(normal_df)}")
        logger.info(f"Anomalous samples: {len(anomalous_df)}")
        
        return normal_df, anomalous_df
    
    def save_processed_data(self, df: pd.DataFrame, filename: str):
        """Save processed data to disk."""
        filepath = os.path.join(self.processed_data_path, filename)
        df.to_csv(filepath, index=False)
        logger.info(f"Saved processed data to: {filepath}")


def main():
    """Main function for standalone execution."""
    preprocessor = DataPreprocessor()
    
    # Load data
    df = preprocessor.load_data()
    
    # Clean data
    df_clean = preprocessor.clean_data(df)
    
    # Save cleaned data
    preprocessor.save_processed_data(df_clean, "cleaned_data.csv")
    
    # Separate normal and anomalous
    normal_df, anomalous_df = preprocessor.separate_normal_anomalous(df_clean)
    
    preprocessor.save_processed_data(normal_df, "normal_data.csv")
    preprocessor.save_processed_data(anomalous_df, "anomalous_data.csv")
    
    logger.info("Data preprocessing completed successfully!")


if __name__ == "__main__":
    main()

