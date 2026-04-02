"""backend/privacy/dp_sgd.py"""

import numpy as np

DP_CLIP_NORM  = 1.0
DP_NOISE_MULT = 0.1
DP_NOISE_STD  = DP_CLIP_NORM * DP_NOISE_MULT   # 0.1


def clip_and_noise(local_weights: list, global_weights: list) -> list:
    """
    DP-SGD (Abadi et al. 2016):
      1. Δw = w_local − w_global
      2. Clip Δw so ‖Δw‖₂ ≤ DP_CLIP_NORM
      3. Add N(0, (DP_NOISE_MULT · DP_CLIP_NORM)²)
      4. Return w_global + noisy_clipped_Δw
    """
    deltas  = [lw - gw for lw, gw in zip(local_weights, global_weights)]
    flat    = np.concatenate([d.flatten() for d in deltas])
    scale   = min(1.0, DP_CLIP_NORM / (np.linalg.norm(flat) + 1e-8))
    clipped = [d * scale for d in deltas]
    noisy   = [d + np.random.normal(0, DP_NOISE_STD, d.shape).astype(d.dtype)
               for d in clipped]
    return [gw + nd for gw, nd in zip(global_weights, noisy)]
