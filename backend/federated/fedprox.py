"""backend/federated/fedprox.py"""

import numpy as np
import tensorflow as tf
from keras import optimizers
from backend.model.architecture import create_model, SEQ_LEN
from backend.privacy.dp_sgd import clip_and_noise, DP_CLIP_NORM

FEDPROX_MU   = 0.01
LABEL_SMOOTH = 0.1
BATCH_SIZE   = 16
LOCAL_EPOCHS = 4
AUTOTUNE     = tf.data.AUTOTUNE


def _label_smooth_loss(y_true, y_pred, vocab_size: int) -> tf.Tensor:
    """Manual label smoothing — SparseCategoricalCrossentropy ignores label_smoothing."""
    y_onehot = tf.one_hot(tf.cast(y_true, tf.int32), vocab_size)
    smooth   = y_onehot * (1.0 - LABEL_SMOOTH) + LABEL_SMOOTH / vocab_size
    return tf.reduce_mean(-tf.reduce_sum(smooth * tf.math.log(y_pred + 1e-9), axis=-1))


def _make_dataset(x: np.ndarray, y: np.ndarray) -> tf.data.Dataset:
    return (tf.data.Dataset
            .from_tensor_slices((x, y))
            .shuffle(min(len(x), 1024), reshuffle_each_iteration=True)
            .batch(BATCH_SIZE, drop_remainder=False)
            .prefetch(AUTOTUNE))


def local_train_fedprox(global_weights: list, x: np.ndarray,
                        y: np.ndarray, vocab_size: int,
                        lr: float) -> tuple:
    """
    FedProx local training:
      • Label-smoothed CE loss
      • Proximal term (μ/2)‖w − w_global‖²
      • Gradient clipping + DP noise on weight delta
    Returns (noisy_weights, n_samples, epoch_loss, accuracy).
    """
    model          = create_model(vocab_size)
    model.set_weights(global_weights)
    global_tensors = [tf.constant(w) for w in global_weights]
    optimizer      = optimizers.Adam(lr)
    dataset        = _make_dataset(x, y)

    epoch_loss = 0.0
    batch_count = 0
    for _ in range(LOCAL_EPOCHS):
        for xb, yb in dataset:
            with tf.GradientTape() as tape:
                preds = model(xb, training=True)
                ce    = _label_smooth_loss(yb, preds, vocab_size)
                prox  = tf.add_n([
                    tf.reduce_sum(tf.square(w - g))
                    for w, g in zip(model.trainable_weights, global_tensors)
                ])
                loss  = ce + (FEDPROX_MU / 2.0) * prox
            grads, _ = tf.clip_by_global_norm(
                tape.gradient(loss, model.trainable_weights), DP_CLIP_NORM)
            optimizer.apply_gradients(zip(grads, model.trainable_weights))
            epoch_loss += float(loss)
            batch_count += 1
    epoch_loss = epoch_loss / max(batch_count, 1)

    preds_all = model.predict(x, verbose=0)
    acc       = float(np.mean(np.argmax(preds_all, axis=1) == y))
    return clip_and_noise(model.get_weights(), global_weights), len(x), epoch_loss, acc
