"""backend/model/predict.py"""

import numpy as np
from backend.data.vocabulary import PAD_ID, UNK_ID
from backend.model.architecture import SEQ_LEN

TRIGRAM_ALPHA = 0.10
BIGRAM_ALPHA  = 0.10
MODEL_WEIGHT  = 1.0 - TRIGRAM_ALPHA - BIGRAM_ALPHA   # 0.80


def predict_next_word(model, vocab: dict, context_words: list,
                      top_k: int = 5,
                      bigram_idx: dict = None,
                      trigram_idx: dict = None) -> list:
    """
    Returns top_k [(word, probability)] pairs.
    Blends: 0.80 * P_model + 0.10 * P_trigram + 0.10 * P_bigram
    """
    inv_vocab = {v: k for k, v in vocab.items()}
    ids = [vocab.get(w.lower(), UNK_ID) for w in context_words]
    if len(ids) < SEQ_LEN:
        ids = [PAD_ID] * (SEQ_LEN - len(ids)) + ids
    else:
        ids = ids[-SEQ_LEN:]

    probs   = model.predict(np.array([ids], dtype=np.int32), verbose=0)[0].astype(np.float64)
    blended = MODEL_WEIGHT * probs

    if trigram_idx is not None:
        key = (ids[-2], ids[-1])
        if key in trigram_idx:
            tg = trigram_idx[key]
            tg_total = sum(tg.values())
            tg_probs = np.zeros_like(probs)
            for wid, cnt in tg.items():
                if wid < len(tg_probs):
                    tg_probs[wid] = cnt / tg_total
            blended += TRIGRAM_ALPHA * tg_probs

    if bigram_idx is not None:
        last_id = ids[-1]
        if last_id in bigram_idx:
            bg = bigram_idx[last_id]
            bg_total = sum(bg.values())
            bg_probs = np.zeros_like(probs)
            for wid, cnt in bg.items():
                if wid < len(bg_probs):
                    bg_probs[wid] = cnt / bg_total
            blended += BIGRAM_ALPHA * bg_probs

    blended /= blended.sum()
    top_ids  = np.argsort(blended)[::-1][:top_k]
    return [(inv_vocab.get(int(i), '<unk>'), round(float(blended[i]), 6))
            for i in top_ids]
