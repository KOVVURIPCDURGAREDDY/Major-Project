"""backend/personalization/finetune.py"""

import os
import numpy as np
import keras
from keras import optimizers, callbacks
from backend.model.architecture import create_model, BahdanauAttention, SEQ_LEN
from backend.data.vocabulary import text_to_ids
from backend.data.client_data import CLIENT_TEXTS
from backend.model.train import make_sequences

PERSONAL_DIR    = os.path.join('backend', 'model', 'saved', 'personalized')
PERSONAL_EPOCHS = 15
PERSONAL_LR     = 5e-4
PERSONAL_BATCH  = 8
VAL_SPLIT       = 0.2
EARLY_STOP_PAT  = 2
MIN_SAMPLES     = SEQ_LEN + 2


def personalize_for_client(global_model: keras.Model, x: np.ndarray,
                            y: np.ndarray, vocab_size: int,
                            client_id: int,
                            force_retrain: bool = False) -> tuple:
    """
    Freeze all layers except the final Dense head, fine-tune on local data.
    Returns (personal_model, stats_dict).
    """
    save_path = os.path.join(PERSONAL_DIR, f'client_{client_id}.keras')

    if not force_retrain and os.path.exists(save_path):
        model = keras.models.load_model(
            save_path,
            compile=False,
            custom_objects={'BahdanauAttention': BahdanauAttention},
        )
        return model, {'cached': True}

    personal_model = create_model(vocab_size)
    personal_model.set_weights(global_model.get_weights())

    for layer in personal_model.layers:
        layer.trainable = (layer.name == 'logits')

    personal_model.compile(
        optimizer=optimizers.Adam(PERSONAL_LR),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy'],
    )

    _, base_acc = personal_model.evaluate(x, y, verbose=0)

    history = personal_model.fit(
        x, y,
        epochs=PERSONAL_EPOCHS,
        batch_size=PERSONAL_BATCH,
        validation_split=VAL_SPLIT,
        callbacks=[callbacks.EarlyStopping(
            monitor='val_loss', patience=EARLY_STOP_PAT,
            restore_best_weights=True, verbose=0)],
        verbose=0,
    )

    _, final_acc = personal_model.evaluate(x, y, verbose=0)

    os.makedirs(PERSONAL_DIR, exist_ok=True)
    personal_model.save(save_path)

    return personal_model, {
        'cached'    : False,
        'base_acc'  : round(float(base_acc),  4),
        'final_acc' : round(float(final_acc), 4),
        'acc_delta' : round(float(final_acc - base_acc), 4),
        'epochs_run': len(history.history['loss']),
        'val_loss'  : round(float(history.history['val_loss'][-1]), 4),
    }


def run_all_personalization(global_model: keras.Model, vocab: dict,
                             force_retrain: bool = False) -> list:
    """Personalize for all clients. Returns list of per-client result dicts."""
    vocab_size = len(vocab)
    results    = []

    for i, text in enumerate(CLIENT_TEXTS):
        client_id = i + 1
        ids = text_to_ids(text, vocab)
        if len(ids) <= MIN_SAMPLES:
            results.append({'client_id': client_id, 'skipped': True,
                            'reason': 'insufficient data'})
            continue

        x, y = make_sequences(ids, SEQ_LEN)
        _, stats = personalize_for_client(
            global_model, x, y, vocab_size,
            client_id=client_id, force_retrain=force_retrain)

        results.append({'client_id': client_id, 'skipped': False, **stats})

    return results


def load_personal_model(client_id: int) -> keras.Model:
    path = os.path.join(PERSONAL_DIR, f'client_{client_id}.keras')
    if not os.path.exists(path):
        raise FileNotFoundError(f'No personalized model for client {client_id}. '
                                f'Run personalization first.')
    return keras.models.load_model(
        path,
        compile=False,
        custom_objects={'BahdanauAttention': BahdanauAttention},
    )
