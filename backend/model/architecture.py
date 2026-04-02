"""backend/model/architecture.py"""

import tensorflow as tf
import keras
from keras import layers, optimizers

SEQ_LEN    = 6
EMBED_DIM  = 96
GRU_UNITS  = 192
ATTN_UNITS = 64
LR         = 8e-3


class BahdanauAttention(keras.Layer):
    """Additive (Bahdanau) self-attention over GRU hidden states."""

    def __init__(self, units: int, **kwargs):
        super().__init__(**kwargs)
        self.units = units
        self.supports_masking = True
        self.W = layers.Dense(units)
        self.V = layers.Dense(1)

    def build(self, input_shape):
        self.W.build(input_shape)
        self.V.build((*input_shape[:-1], self.units))
        super().build(input_shape)

    def call(self, hidden_seq, mask=None):                 # (B, T, H)
        score = self.V(tf.nn.tanh(self.W(hidden_seq)))     # (B, T, 1)
        if mask is not None:
            mask = tf.cast(mask[:, :, tf.newaxis], score.dtype)
            score = tf.where(mask > 0, score, tf.fill(tf.shape(score), -1e9))
        weights = tf.nn.softmax(score, axis=1)             # (B, T, 1)
        return tf.reduce_sum(weights * hidden_seq, axis=1)  # (B, H)

    def compute_mask(self, inputs, mask=None):
        return None

    def get_config(self):
        cfg = super().get_config()
        cfg.update({'units': self.units})
        return cfg


def create_model(vocab_size: int) -> keras.Model:
    """Attention-GRU: Embedding → GRU → BahdanauAttention → Dropout → Dense."""
    inp = keras.Input(shape=(SEQ_LEN,), name='token_ids')
    x   = layers.Embedding(vocab_size, EMBED_DIM, mask_zero=True, name='embed')(inp)
    x   = layers.GRU(GRU_UNITS, return_sequences=True, name='gru')(x)
    x   = BahdanauAttention(ATTN_UNITS, name='attention')(x)
    x   = layers.Dropout(0.2)(x)
    out = layers.Dense(vocab_size, activation='softmax', name='logits')(x)
    model = keras.Model(inp, out, name='attn_gru_keyboard')
    model.compile(
        optimizer=optimizers.Adam(LR),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy'],
    )
    return model
