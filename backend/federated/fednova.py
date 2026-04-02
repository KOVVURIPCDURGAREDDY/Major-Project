"""backend/federated/fednova.py"""


def fed_nova(global_weights: list, client_weights_list: list,
             client_sizes: list, local_steps_list: list) -> list:
    """
    FedNova (Li et al. 2021): normalize each client update by local step
    count τ_i before weighted averaging. Corrects objective inconsistency
    from heterogeneous data sizes.
    """
    total       = sum(client_sizes)
    norm_deltas = []
    for cw, n, tau in zip(client_weights_list, client_sizes, local_steps_list):
        tau = max(tau, 1)
        norm_deltas.append((
            [(cw[i] - global_weights[i]) / tau for i in range(len(global_weights))],
            n,
        ))
    agg_delta = [
        sum(nd[i] * (n / total) for nd, n in norm_deltas)
        for i in range(len(global_weights))
    ]
    return [global_weights[i] + agg_delta[i] for i in range(len(global_weights))]
