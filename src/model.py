"""
Autoencoder Model Module
Defines the neural network architecture for anomaly detection.
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from typing import List, Optional
import logging
import yaml
import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class Autoencoder:
    """Autoencoder model for unsupervised anomaly detection."""
    
    def __init__(self, config_path: str = "config.yaml"):
        """Initialize autoencoder with configuration."""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.model = None
        self.encoder = None
        self.decoder = None
        
        # Model architecture parameters
        self.input_dim = self.config['model']['input_dim']
        self.encoding_dim = self.config['model']['encoding_dim']
        self.hidden_layers = self.config['model']['hidden_layers']
        self.activation = self.config['model']['activation']
        self.output_activation = self.config['model']['output_activation']
        self.dropout_rate = self.config['model']['dropout_rate']
        
        # Training parameters
        self.learning_rate = self.config['training']['learning_rate']
        self.optimizer_name = self.config['training']['optimizer']
    
    def build_model(self, input_dim: int):
        """
        Build the autoencoder architecture.
        
        Args:
            input_dim: Number of input features
        """
        self.input_dim = input_dim
        logger.info(f"Building autoencoder with input dimension: {input_dim}")
        
        # Input layer
        input_layer = layers.Input(shape=(input_dim,), name='input')
        
        # Encoder
        x = input_layer
        for i, hidden_dim in enumerate(self.hidden_layers):
            x = layers.Dense(
                hidden_dim,
                activation=self.activation,
                name=f'encoder_dense_{i+1}'
            )(x)
            x = layers.Dropout(self.dropout_rate, name=f'encoder_dropout_{i+1}')(x)
        
        # Bottleneck (encoding layer)
        encoded = layers.Dense(
            self.encoding_dim,
            activation=self.activation,
            name='encoded'
        )(x)
        
        # Decoder (symmetric to encoder)
        x = encoded
        for i, hidden_dim in enumerate(reversed(self.hidden_layers)):
            x = layers.Dense(
                hidden_dim,
                activation=self.activation,
                name=f'decoder_dense_{i+1}'
            )(x)
            x = layers.Dropout(self.dropout_rate, name=f'decoder_dropout_{i+1}')(x)
        
        # Output layer
        decoded = layers.Dense(
            input_dim,
            activation=self.output_activation,
            name='decoded'
        )(x)
        
        # Create models
        self.model = models.Model(input_layer, decoded, name='autoencoder')
        
        # Create encoder model
        self.encoder = models.Model(input_layer, encoded, name='encoder')
        
        # Create decoder model
        encoded_input = layers.Input(shape=(self.encoding_dim,))
        decoder_layer = encoded_input
        for layer in self.model.layers[len(self.hidden_layers) + 2:]:
            if 'decoder' in layer.name:
                decoder_layer = layer(decoder_layer)
        self.decoder = models.Model(encoded_input, decoder_layer, name='decoder')
        
        # Compile model
        optimizer = self._get_optimizer()
        self.model.compile(
            optimizer=optimizer,
            loss='mse',  # Mean Squared Error for reconstruction
            metrics=['mae']  # Mean Absolute Error
        )
        
        logger.info("Autoencoder model built successfully")
        self._print_model_summary()
    
    def _get_optimizer(self):
        """Get optimizer based on configuration."""
        if self.optimizer_name.lower() == 'adam':
            return keras.optimizers.Adam(learning_rate=self.learning_rate)
        elif self.optimizer_name.lower() == 'sgd':
            return keras.optimizers.SGD(learning_rate=self.learning_rate)
        elif self.optimizer_name.lower() == 'rmsprop':
            return keras.optimizers.RMSprop(learning_rate=self.learning_rate)
        else:
            logger.warning(f"Unknown optimizer: {self.optimizer_name}. Using Adam.")
            return keras.optimizers.Adam(learning_rate=self.learning_rate)
    
    def _print_model_summary(self):
        """Print model architecture summary."""
        logger.info("\n" + "="*50)
        logger.info("Autoencoder Architecture Summary")
        logger.info("="*50)
        self.model.summary(print_fn=logger.info)
        logger.info("="*50 + "\n")
    
    def train(self, X_train, X_val, epochs: int, batch_size: int, 
              callbacks: Optional[List] = None):
        """
        Train the autoencoder model.
        
        Args:
            X_train: Training data
            X_val: Validation data
            epochs: Number of training epochs
            batch_size: Batch size
            callbacks: List of Keras callbacks
        
        Returns:
            Training history
        """
        if self.model is None:
            raise ValueError("Model not built. Call build_model() first.")
        
        logger.info("Starting training...")
        logger.info(f"Training samples: {len(X_train)}")
        logger.info(f"Validation samples: {len(X_val)}")
        
        history = self.model.fit(
            X_train, X_train,  # Autoencoder: input = target
            epochs=epochs,
            batch_size=batch_size,
            validation_data=(X_val, X_val),
            callbacks=callbacks if callbacks else [],
            verbose=1
        )
        
        logger.info("Training completed!")
        return history
    
    def predict(self, X):
        """
        Reconstruct input data.
        
        Args:
            X: Input data
        
        Returns:
            Reconstructed data
        """
        if self.model is None:
            raise ValueError("Model not built. Call build_model() first.")
        
        return self.model.predict(X, verbose=0)
    
    def encode(self, X):
        """
        Encode input data to latent representation.
        
        Args:
            X: Input data
        
        Returns:
            Encoded representation
        """
        if self.encoder is None:
            raise ValueError("Encoder not built. Call build_model() first.")
        
        return self.encoder.predict(X, verbose=0)
    
    def calculate_reconstruction_error(self, X):
        """
        Calculate reconstruction error (MSE) for each sample.
        
        Args:
            X: Input data
        
        Returns:
            Array of reconstruction errors
        """
        X_pred = self.predict(X)
        # Calculate MSE manually for each sample
        mse = np.mean((X - X_pred) ** 2, axis=1)
        return mse
    
    def save_model(self, filepath: str):
        """Save the model to disk."""
        if self.model is None:
            raise ValueError("Model not built. Cannot save.")
        
        self.model.save(filepath)
        logger.info(f"Model saved to: {filepath}")
    
    def load_model(self, filepath: str):
        """Load the model from disk."""
        try:
            # Try loading with custom objects
            self.model = keras.models.load_model(filepath, compile=False)
            # Recompile with the same settings
            optimizer = self._get_optimizer()
            self.model.compile(
                optimizer=optimizer,
                loss='mse',
                metrics=['mae']
            )
        except Exception as e:
            logger.warning(f"Standard load failed: {e}. Trying alternative method...")
            # Alternative: load weights only (requires model to be built first)
            # For now, just try loading without compile
            self.model = keras.models.load_model(filepath, compile=False)
        
        logger.info(f"Model loaded from: {filepath}")
        
        # Reconstruct encoder and decoder
        # This is a simplified approach - in production, you might want to save them separately
        input_layer = self.model.input
        encoded_layer = None
        for layer in self.model.layers:
            if layer.name == 'encoded':
                encoded_layer = layer.output
                break
        
        if encoded_layer is not None:
            self.encoder = models.Model(input_layer, encoded_layer, name='encoder')


def main():
    """Main function for testing the model."""
    import numpy as np
    
    # Create dummy data
    input_dim = 50
    n_samples = 1000
    
    X = np.random.randn(n_samples, input_dim)
    
    # Build and train model
    autoencoder = Autoencoder()
    autoencoder.build_model(input_dim)
    
    # Split data
    split_idx = int(0.8 * n_samples)
    X_train = X[:split_idx]
    X_val = X[split_idx:]
    
    # Train
    history = autoencoder.train(
        X_train, X_val,
        epochs=10,
        batch_size=32
    )
    
    # Test reconstruction
    errors = autoencoder.calculate_reconstruction_error(X_val)
    print(f"Mean reconstruction error: {errors.mean():.4f}")


if __name__ == "__main__":
    main()

