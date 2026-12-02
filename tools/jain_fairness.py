"""Equivalente a tools.jainFairness (Vienna 5G SL Simulator)."""
import numpy as np


def _get(obj, name):
    return obj[name] if isinstance(obj, dict) else getattr(obj, name)


def jain_fairness(result):
    """Índice de justiça de Jain sobre a vazão DL dos usuários.

    input:
        result: objeto/dict com result.userThroughputBit.DL [nUsers x nSlots]
    output:
        jainFairness: [1]double (array 1D com um elemento por coluna de T)
    """
    throughput = np.asarray(_get(_get(result, 'userThroughputBit'), 'DL'), dtype=float)
    if throughput.ndim == 1:
        throughput = throughput[:, np.newaxis]
    T = np.sum(throughput, axis=1, keepdims=True)  # [nUsers x 1]
    return np.sum(T, axis=0) ** 2 / T.shape[0] / np.sum(T ** 2, axis=0)
