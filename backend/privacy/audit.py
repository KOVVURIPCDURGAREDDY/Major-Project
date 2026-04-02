"""backend/privacy/audit.py"""

import numpy as np
from keras import losses as keras_losses
from backend.data.vocabulary import build_vocab, text_to_ids
from backend.data.client_data import CLIENT_TEXTS
from backend.model.architecture import create_model, SEQ_LEN
from backend.privacy.dp_sgd import DP_CLIP_NORM, DP_NOISE_MULT

BATCH_SIZE   = 16
LOCAL_EPOCHS = 4


# ── Membership Inference ───────────────────────────────────────────────────────
def membership_inference_test(model, vocab: dict) -> dict:
    from backend.model.train import make_sequences
    results = {}
    loss_fn = keras_losses.SparseCategoricalCrossentropy()

    for i, text in enumerate(CLIENT_TEXTS):
        ids = text_to_ids(text, vocab)
        if len(ids) <= SEQ_LEN + 1:
            continue
        x, y = make_sequences(ids, SEQ_LEN)

        # Split: first 80% = "member" (train-like), last 20% = "non-member" (held-out)
        split = max(1, int(len(x) * 0.8))
        x_mem,  y_mem  = x[:split],  y[:split]
        x_held, y_held = x[split:],  y[split:]

        loss_mem  = float(loss_fn(y_mem,  model.predict(x_mem,  verbose=0)).numpy())
        loss_held = float(loss_fn(y_held, model.predict(x_held, verbose=0)).numpy())

        results[f'client_{i+1}'] = {
            'member_loss'  : round(loss_mem,              4),
            'nonmember_loss': round(loss_held,            4),
            'gap'          : round(loss_held - loss_mem,  4),
        }

    gaps = [v['gap'] for v in results.values()]
    results['avg_gap'] = round(float(np.mean(gaps)), 4) if gaps else 0.0
    return results


# ── Rényi DP Accountant ────────────────────────────────────────────────────────
def _rdp_gaussian(alpha: float, sigma: float, q: float) -> float:
    return alpha * (q ** 2) / (2.0 * (sigma ** 2))


def _rdp_to_dp(rdp: float, alpha: float, delta: float) -> float:
    if alpha <= 1:
        return float('inf')
    return rdp + np.log(1.0 / delta) / (alpha - 1.0)


def estimate_privacy_budget_rdp(n_samples: int, noise_mult: float,
                                 n_rounds: int,
                                 batch_size: int = BATCH_SIZE,
                                 delta: float = 1e-5) -> dict:
    q     = batch_size / max(n_samples, 1)
    steps = n_rounds * max(1, n_samples // batch_size) * LOCAL_EPOCHS
    best_eps, best_alpha = float('inf'), 2
    for alpha in [2, 4, 8, 16, 32, 64]:
        eps = _rdp_to_dp(_rdp_gaussian(alpha, noise_mult, q) * steps, alpha, delta)
        if eps < best_eps:
            best_eps, best_alpha = eps, alpha
    return {
        'epsilon'      : round(best_eps,  4),
        'best_alpha'   : best_alpha,
        'delta'        : delta,
        'steps'        : steps,
        'subsampling_q': round(q, 6),
    }


# ── Weight Sensitivity ─────────────────────────────────────────────────────────
def weight_sensitivity(model) -> dict:
    result = {}
    for layer in model.layers:
        ws = layer.get_weights()
        if ws:
            norms = [float(np.linalg.norm(w)) for w in ws]
            result[layer.name] = {'max_norm': round(max(norms), 4)}
    return result


# ── Gradient Leakage Risk ──────────────────────────────────────────────────────
def gradient_leakage_risk(model, vocab: dict) -> dict:
    from backend.model.train import make_sequences
    base_weights  = model.get_weights()
    client_deltas = []

    for text in CLIENT_TEXTS:
        ids = text_to_ids(text, vocab)
        if len(ids) <= SEQ_LEN + 1:
            continue
        x, y = make_sequences(ids, SEQ_LEN)
        tmp  = create_model(len(vocab))
        tmp.set_weights(base_weights)
        tmp.compile(optimizer='adam', loss='sparse_categorical_crossentropy')
        tmp.fit(x, y, epochs=1, batch_size=BATCH_SIZE, verbose=0)
        delta = np.concatenate([
            (lw - gw).flatten()
            for lw, gw in zip(tmp.get_weights(), base_weights)
        ])
        client_deltas.append(delta)

    results, sims = {}, []
    for i in range(len(client_deltas)):
        for j in range(i + 1, len(client_deltas)):
            a, b = client_deltas[i], client_deltas[j]
            cos  = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))
            sims.append(cos)
            results[f'client_{i+1}_vs_{j+1}'] = round(cos, 4)
    results['avg_cosine_sim'] = round(float(np.mean(sims)), 4) if sims else 0.0
    return results


# ── Full Audit Report ──────────────────────────────────────────────────────────
def run_full_audit(model, vocab: dict, n_rounds: int) -> dict:
    total_samples = sum(len(text_to_ids(t, vocab)) for t in CLIENT_TEXTS)
    avg_samples   = total_samples // len(CLIENT_TEXTS)

    mi  = membership_inference_test(model, vocab)
    rdp = estimate_privacy_budget_rdp(avg_samples, DP_NOISE_MULT, n_rounds)
    ws  = weight_sensitivity(model)
    gl  = gradient_leakage_risk(model, vocab)

    return {
        'membership_inference': mi,
        'rdp_budget'          : rdp,
        'weight_sensitivity'  : ws,
        'gradient_leakage'    : gl,
        'dp_config'           : {
            'clip_norm'  : DP_CLIP_NORM,
            'noise_mult' : DP_NOISE_MULT,
            'noise_std'  : DP_CLIP_NORM * DP_NOISE_MULT,
        },
    }
