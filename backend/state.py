"""
backend/state.py
Global application state — model, vocab, indexes loaded once at startup.
"""

import os
import keras
from backend.model.architecture import BahdanauAttention
from backend.data.vocabulary import (build_vocab, build_bigram_index,
                                      build_trigram_index)
from backend.data.client_data import CLIENT_TEXTS
from backend.model.train import MODEL_SAVE_PATH, NUM_ROUNDS
from backend.privacy.dp_sgd import DP_CLIP_NORM, DP_NOISE_MULT
from backend.federated.fedprox import FEDPROX_MU, LOCAL_EPOCHS, BATCH_SIZE
from backend.model.predict import TRIGRAM_ALPHA, BIGRAM_ALPHA, MODEL_WEIGHT

# Mutable state dict — populated by load_model_state()
_state = {
    'model'      : None,
    'vocab'      : None,
    'bigram_idx' : None,
    'trigram_idx': None,
    'loaded'     : False,
    'train_history': [],
}


def load_model_state():
    """Load vocab + indexes always; load model only if saved file exists."""
    vocab       = build_vocab(CLIENT_TEXTS)
    bigram_idx  = build_bigram_index(CLIENT_TEXTS, vocab)
    trigram_idx = build_trigram_index(CLIENT_TEXTS, vocab)

    _state['vocab']       = vocab
    _state['bigram_idx']  = bigram_idx
    _state['trigram_idx'] = trigram_idx

    # Check new save path first, then fall back to legacy root-level model
    candidate_paths = [
        MODEL_SAVE_PATH,
        'gru_federated_keyboard.keras',
    ]
    for path in candidate_paths:
        if os.path.exists(path):
            try:
                model = keras.models.load_model(
                    path,
                    custom_objects={'BahdanauAttention': BahdanauAttention},
                )
                _state['model']  = model
                _state['loaded'] = True
                print(f'  [OK] Loaded model from: {path}')
                return True
            except Exception as e:
                print(f'  [ERR] Failed to load {path}: {e}')

    return _state['loaded']


def get_state() -> dict:
    return _state


def set_model(model, history: list):
    _state['model']         = model
    _state['loaded']        = True
    _state['train_history'] = history


def get_config() -> dict:
    return {
        'num_rounds'   : NUM_ROUNDS,
        'local_epochs' : LOCAL_EPOCHS,
        'batch_size'   : BATCH_SIZE,
        'fedprox_mu'   : FEDPROX_MU,
        'dp_clip_norm' : DP_CLIP_NORM,
        'dp_noise_mult': DP_NOISE_MULT,
        'trigram_alpha': TRIGRAM_ALPHA,
        'bigram_alpha' : BIGRAM_ALPHA,
        'model_weight' : MODEL_WEIGHT,
    }
