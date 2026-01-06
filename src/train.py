"""
Training Script
Trains the autoencoder model on normal network traffic data.
"""

import pandas as pd
import numpy as np
import yaml
import os
from pathlib import Path
import logging
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
import matplotlib.pyplot as plt

from data_preprocessing import DataPreprocessor
from feature_engineering import FeatureEngineer
from model import Autoencoder

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class Trainer:
    """Handles training of the autoencoder model."""
    
    def __init__(self, config_path: str = "config.yaml"):
        """Initialize trainer with configuration."""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.preprocessor = DataPreprocessor(config_path)
        self.feature_engineer = FeatureEngineer(config_path)
        self.autoencoder = Autoencoder(config_path)
        
        # Training parameters
        self.epochs = self.config['training']['epochs']
        self.batch_size = self.config['training']['batch_size']
        self.model_save_path = self.config['training']['model_save_path']
        
        # Create directories
        Path(os.path.dirname(self.model_save_path)).mkdir(parents=True, exist_ok=True)
    
    def load_and_prepare_data(self):
        """
        Load and prepare training data (only normal traffic).
        
        Returns:
            Tuple of (X_train, X_val, X_test) - all normalized and processed
        """
        logger.info("Loading and preparing data...")
        
        # Load data
        df = self.preprocessor.load_data()
        df_clean = self.preprocessor.clean_data(df)
        
        # Separate normal and anomalous
        normal_df, _ = self.preprocessor.separate_normal_anomalous(df_clean)
        
        logger.info(f"Using {len(normal_df)} normal samples for training")
        
        # Feature engineering on normal data
        df_processed = self.feature_engineer.process_features(normal_df, fit=True)
        
        # Convert to numpy array
        X = df_processed.values
        
        # Split data
        train_split = self.config['data']['train_split']
        val_split = self.config['data']['validation_split']
        test_split = self.config['data']['test_split']
        
        n_samples = len(X)
        n_train = int(train_split * n_samples)
        n_val = int(val_split * n_samples)
        
        X_train = X[:n_train]
        X_val = X[n_train:n_train + n_val]
        X_test = X[n_train + n_val:]
        
        logger.info(f"Training set: {len(X_train)} samples")
        logger.info(f"Validation set: {len(X_val)} samples")
        logger.info(f"Test set: {len(X_test)} samples")
        logger.info(f"Feature dimension: {X_train.shape[1]}")
        
        return X_train, X_val, X_test
    
    def setup_callbacks(self):
        """Setup training callbacks."""
        callbacks = []
        
        # Early stopping
        if self.config['training']['early_stopping']['enabled']:
            early_stopping = EarlyStopping(
                monitor=self.config['training']['early_stopping']['monitor'],
                patience=self.config['training']['early_stopping']['patience'],
                restore_best_weights=True,
                verbose=1
            )
            callbacks.append(early_stopping)
        
        # Model checkpoint
        model_checkpoint = ModelCheckpoint(
            self.model_save_path,
            monitor='val_loss',
            save_best_only=True,
            verbose=1
        )
        callbacks.append(model_checkpoint)
        
        # Learning rate reduction
        reduce_lr = ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1
        )
        callbacks.append(reduce_lr)
        
        return callbacks
    
    def train(self):
        """Main training function."""
        logger.info("="*60)
        logger.info("Starting Autoencoder Training")
        logger.info("="*60)
        
        # Load and prepare data
        X_train, X_val, X_test = self.load_and_prepare_data()
        
        # Build model
        input_dim = X_train.shape[1]
        self.autoencoder.build_model(input_dim)
        
        # Update config with actual input dimension
        self.config['model']['input_dim'] = input_dim
        with open('config.yaml', 'w') as f:
            yaml.dump(self.config, f, default_flow_style=False)
        
        # Setup callbacks
        callbacks = self.setup_callbacks()
        
        # Train model
        history = self.autoencoder.train(
            X_train, X_val,
            epochs=self.epochs,
            batch_size=self.batch_size,
            callbacks=callbacks
        )
        
        # Evaluate on test set
        logger.info("Evaluating on test set...")
        test_errors = self.autoencoder.calculate_reconstruction_error(X_test)
        logger.info(f"Test set - Mean reconstruction error: {test_errors.mean():.4f}")
        logger.info(f"Test set - Std reconstruction error: {test_errors.std():.4f}")
        
        # Plot training history
        self.plot_training_history(history)
        
        logger.info("="*60)
        logger.info("Training completed successfully!")
        logger.info(f"Model saved to: {self.model_save_path}")
        logger.info("="*60)
        
        return history
    
    def plot_training_history(self, history):
        """Plot training history."""
        plots_dir = Path(self.config['evaluation']['plots_dir'])
        plots_dir.mkdir(parents=True, exist_ok=True)
        
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        
        # Plot loss
        axes[0].plot(history.history['loss'], label='Training Loss')
        axes[0].plot(history.history['val_loss'], label='Validation Loss')
        axes[0].set_title('Model Loss')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss (MSE)')
        axes[0].legend()
        axes[0].grid(True)
        
        # Plot MAE
        axes[1].plot(history.history['mae'], label='Training MAE')
        axes[1].plot(history.history['val_mae'], label='Validation MAE')
        axes[1].set_title('Model MAE')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('MAE')
        axes[1].legend()
        axes[1].grid(True)
        
        plt.tight_layout()
        plot_path = plots_dir / 'training_history.png'
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        logger.info(f"Training history plot saved to: {plot_path}")
        plt.close()


def main():
    """Main function."""
    trainer = Trainer()
    trainer.train()


if __name__ == "__main__":
    main()

