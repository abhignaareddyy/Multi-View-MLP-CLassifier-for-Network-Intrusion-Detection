"""
models/classifier.py
────────────────────
Final MLP classifier trained on combined latent representations.
Architecture: Input → 128 → 64 → 32 → N_CLASSES
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model, callbacks


def build_classifier(
    input_dim: int,
    n_classes: int,
    hidden_dims: tuple = (128, 64, 32),
    dropout_rates: tuple = (0.3, 0.2, 0.1),
    learning_rate: float = 5e-4,
    name: str = 'MultiView_IDS_Classifier',
) -> Model:
    """
    Build MLP classifier with paper architecture: 128 → 64 → 32 → output.

    Args:
        input_dim   : Size of combined latent input
        n_classes   : Number of output classes (≥2)
        hidden_dims : Sizes of hidden dense layers
        dropout_rates: Dropout after each hidden layer
        learning_rate: Adam optimizer LR

    Returns:
        Compiled Keras Model
    """
    assert len(hidden_dims) == len(dropout_rates), "Each hidden layer needs a dropout rate"

    inp = layers.Input(shape=(input_dim,), name='clf_input')
    x   = inp

    for i, (h, dr) in enumerate(zip(hidden_dims, dropout_rates)):
        x = layers.Dense(h, activation='relu', name=f'dense_{h}')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(dr)(x)

    if n_classes == 2:
        out  = layers.Dense(1, activation='sigmoid', name='output')(x)
        loss = 'binary_crossentropy'
    else:
        out  = layers.Dense(n_classes, activation='softmax', name='output')(x)
        loss = 'sparse_categorical_crossentropy'

    model = Model(inp, out, name=name)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss=loss,
        metrics=['accuracy'],
    )
    return model


def classifier_callbacks(patience: int = 10):
    return [
        callbacks.EarlyStopping(
            monitor='val_loss', patience=patience, restore_best_weights=True
        ),
        callbacks.ReduceLROnPlateau(
            monitor='val_loss', factor=0.5, patience=max(patience // 2, 4),
            min_lr=1e-6
        ),
    ]


def predict_classes(model: Model, X: np.ndarray, n_classes: int, batch_size: int = 2048):
    """Return (y_pred, y_prob_full) arrays."""
    y_prob = model.predict(X, batch_size=batch_size, verbose=0)
    if n_classes == 2:
        y_pred      = (y_prob.flatten() > 0.5).astype(int)
        y_prob_full = np.column_stack([1 - y_prob.flatten(), y_prob.flatten()])
    else:
        y_pred      = np.argmax(y_prob, axis=1)
        y_prob_full = y_prob
    return y_pred, y_prob_full
