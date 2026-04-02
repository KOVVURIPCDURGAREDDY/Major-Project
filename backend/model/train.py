"""backend/model/train.py"""

import os
import numpy as np
from backend.data.vocabulary import (build_vocab, build_bigram_index,
                                      build_trigram_index, text_to_ids)
from backend.data.client_data import CLIENT_TEXTS
from backend.model.architecture import create_model, SEQ_LEN
from backend.federated.fedprox import local_train_fedprox, BATCH_SIZE, LOCAL_EPOCHS
from backend.federated.fednova import fed_nova

NUM_ROUNDS  = 25
NUM_CLIENTS = 5
LR          = 8e-3
LR_MIN      = 1e-4

MODEL_SAVE_PATH  = os.path.join('backend', 'model', 'saved', 'gru_federated_keyboard.keras')
TFLITE_SAVE_PATH = os.path.join('backend', 'model', 'saved', 'keyboard_model.tflite')


def make_sequences(token_ids: list, seq_len: int):
    xs, ys = [], []
    for i in range(len(token_ids) - seq_len):
        xs.append(token_ids[i: i + seq_len])
        ys.append(token_ids[i + seq_len])
    return np.array(xs, dtype=np.int32), np.array(ys, dtype=np.int32)


def cosine_lr(rnd: int, total_rounds: int) -> float:
    cos = 0.5 * (1.0 + np.cos(np.pi * rnd / total_rounds))
    return float(LR_MIN + (LR - LR_MIN) * cos)


def prepare_datasets(vocab: dict) -> list:
    datasets = []
    for text in CLIENT_TEXTS:
        ids = text_to_ids(text, vocab)
        if len(ids) > SEQ_LEN + 1:
            x, y = make_sequences(ids, SEQ_LEN)
            datasets.append((x, y))
        else:
            datasets.append(None)
    return datasets


def run_federated_training(progress_callback=None) -> dict:
    """
    Run full FL training loop.
    progress_callback(round, total, loss, acc) called each round if provided.
    Returns dict with model, vocab, bigram_idx, trigram_idx, history.
    """
    vocab       = build_vocab(CLIENT_TEXTS)
    bigram_idx  = build_bigram_index(CLIENT_TEXTS, vocab)
    trigram_idx = build_trigram_index(CLIENT_TEXTS, vocab)
    vocab_size  = len(vocab)
    datasets    = prepare_datasets(vocab)
    valid_idx   = [i for i, d in enumerate(datasets) if d is not None]

    global_model   = create_model(vocab_size)
    global_weights = global_model.get_weights()
    history        = []
    best_acc       = 0.0

    for rnd in range(1, NUM_ROUNDS + 1):
        lr      = cosine_lr(rnd, NUM_ROUNDS)
        sampled = np.random.choice(
            valid_idx, min(NUM_CLIENTS, len(valid_idx)), replace=False
        ).tolist()

        cw_list, sizes, losses, accs, steps_list = [], [], [], [], []
        for cid in sampled:
            x, y  = datasets[cid]
            steps = max(1, len(x) // BATCH_SIZE) * LOCAL_EPOCHS
            w, n, loss, acc = local_train_fedprox(
                global_weights, x, y, vocab_size, lr=lr)
            cw_list.append(w)
            sizes.append(n)
            losses.append(loss)
            accs.append(acc)
            steps_list.append(steps)

        global_weights = fed_nova(global_weights, cw_list, sizes, steps_list)
        global_model.set_weights(global_weights)

        avg_loss = float(np.mean(losses))
        avg_acc  = float(np.mean(accs))
        best_acc = max(best_acc, avg_acc)

        entry = {'round': rnd, 'lr': round(lr, 6),
                 'loss': round(avg_loss, 4), 'acc': round(avg_acc, 4)}
        history.append(entry)

        if progress_callback:
            progress_callback(rnd, NUM_ROUNDS, avg_loss, avg_acc)

    os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)
    global_model.save(MODEL_SAVE_PATH)
    _export_tflite(global_model, vocab)

    return {
        'model'      : global_model,
        'vocab'      : vocab,
        'bigram_idx' : bigram_idx,
        'trigram_idx': trigram_idx,
        'history'    : history,
        'best_acc'   : round(best_acc, 4),
        'vocab_size' : vocab_size,
    }


def _export_tflite(model, vocab: dict):
    import tensorflow as tf

    def representative_dataset():
        for text in CLIENT_TEXTS:
            ids = text_to_ids(text, vocab)
            if len(ids) > SEQ_LEN + 1:
                x, _ = make_sequences(ids, SEQ_LEN)
                for row in x[:50]:
                    yield [row.reshape(1, SEQ_LEN).astype(np.float32)]

    try:
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.representative_dataset = representative_dataset
        converter.target_spec.supported_ops = [
            tf.lite.OpsSet.TFLITE_BUILTINS_INT8,
            tf.lite.OpsSet.TFLITE_BUILTINS,
        ]
        tflite_model = converter.convert()
    except Exception:
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        tflite_model = converter.convert()

    with open(TFLITE_SAVE_PATH, 'wb') as f:
        f.write(tflite_model)
