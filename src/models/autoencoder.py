"""
models/autoencoder.py
─────────────────────
MLP Autoencoder for self-supervised anomaly detection.
Trained on benign-only traffic; anomalies show high reconstruction error.
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model, callbacks


def build_mlp_autoencoder(
    input_dim: int,
    encoding_dim: int = 32,
    hidden_dims: list = None,
    dropout_rate: float = 0.1,
    learning_rate: float = 1e-3,
    name: str = 'AE',
):
    """
    Build a symmetric MLP Autoencoder.

    Architecture:
        Input → [hidden_dims] → Bottleneck(encoding_dim) → [rev hidden_dims] → Output

    Args:
        input_dim     : Number of input features
        encoding_dim  : Bottleneck dimensionality
        hidden_dims   : List of hidden layer sizes for encoder half
        dropout_rate  : Dropout rate applied in each layer
        learning_rate : Adam learning rate
        name          : Prefix for layer names

    Returns:
        (autoencoder, encoder) — both Keras Model objects
    """
    if hidden_dims is None:
        hidden_dims = [128, 64]

    inp = layers.Input(shape=(input_dim,), name=f'{name}_input')

    # ── Encoder ──────────────────────────────────────────────────────────────
    x = inp
    for i, h in enumerate(hidden_dims):
        x = layers.Dense(h, activation='relu', name=f'{name}_enc_{i}')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(dropout_rate)(x)
    encoded = layers.Dense(encoding_dim, activation='relu', name=f'{name}_bottleneck')(x)

    # ── Decoder ──────────────────────────────────────────────────────────────
    x = encoded
    for i, h in enumerate(reversed(hidden_dims)):
        x = layers.Dense(h, activation='relu', name=f'{name}_dec_{i}')(x)
        x = layers.Dropout(dropout_rate)(x)
    decoded = layers.Dense(input_dim, activation='linear', name=f'{name}_output')(x)

    autoencoder = Model(inp, decoded, name=f'{name}_autoencoder')
    encoder     = Model(inp, encoded, name=f'{name}_encoder')

    autoencoder.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss='mse',
    )
    return autoencoder, encoder


def default_ae_callbacks(patience: int = 8):
    return [
        callbacks.EarlyStopping(
            monitor='val_loss', patience=patience, restore_best_weights=True
        ),
        callbacks.ReduceLROnPlateau(
            monitor='val_loss', factor=0.5, patience=max(patience // 2, 3),
            min_lr=1e-6
        ),
    ]


def train_autoencoder(
    autoencoder: Model,
    X_benign: np.ndarray,
    epochs: int = 60,
    batch_size: int = 512,
    val_split: float = 0.1,
    patience: int = 8,
    verbose: int = 0,
):
    """Train autoencoder on benign-only data."""
    return autoencoder.fit(
        X_benign, X_benign,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=val_split,
        callbacks=default_ae_callbacks(patience),
        verbose=verbose,
    )


def compute_reconstruction_error(
    autoencoder: Model,
    X: np.ndarray,
    batch_size: int = 2048,
) -> np.ndarray:
    """Compute per-sample MSE reconstruction error."""
    X_recon = autoencoder.predict(X, batch_size=batch_size, verbose=0)
    return np.mean((X - X_recon) ** 2, axis=1)


def find_optimal_threshold(
    errors: np.ndarray,
    true_binary: np.ndarray,
    percentile_range: tuple = (80, 99),
    n_steps: int = 40,
    max_samples: int = 20000,
) -> tuple:
    """
    Find threshold that maximizes F1 score on a subsample.

    Returns:
        (best_threshold, best_f1)
    """
    from sklearn.metrics import f1_score

    idx = np.random.choice(len(errors), min(max_samples, len(errors)), replace=False)
    e   = errors[idx]
    y   = true_binary[idx]

    best_f1, best_t = 0.0, np.percentile(e, 90)
    for pct in np.linspace(*percentile_range, n_steps):
        t  = np.percentile(e, pct)
        p  = (e > t).astype(int)
        f1 = f1_score(y, p, zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = f1, t
    return best_t, best_f1
