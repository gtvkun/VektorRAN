"""Stubs para dependências de small_scale_fading ainda não portadas.

Implementam o mínimo necessário (as funções matemáticas triviais de ``tools``
são implementadas de verdade, pois são de uma linha no Vienna).
"""
import hashlib
import json

import numpy as np


def dB_to(x):
    """STUB: portar tools.dBto (Vienna) -- converte dB para linear."""
    return 10.0 ** (np.asarray(x, dtype=float) / 10.0)


def wrap_angle_to_180(angle_degree):
    """STUB: portar tools.wrapAngleTo180 (Vienna) -- mod(a + 180, 360) - 180."""
    return np.mod(angle_degree + 180, 360) - 180


def wrap_angle_to_360(angle_degree):
    """STUB: portar tools.wrapAngleTo360 (Vienna) -- mod(a, 360)."""
    return np.mod(angle_degree, 360)


def data_hash(data, opts=None):
    """STUB: portar tools.DataHash.DataHash (Vienna).

    Calcula SHA-1 (hex) de uma serialização JSON canônica do dict. NÃO gera o
    mesmo hash que o DataHash do MATLAB, portanto nomes de arquivos de traces
    gerados pelo MATLAB não são reaproveitados.
    """
    def _conv(v):
        if isinstance(v, np.ndarray):
            return [_conv(e) for e in v.ravel(order='F').tolist()] + ['shape', list(v.shape)]
        if isinstance(v, (np.floating, float)):
            return float(v)
        if isinstance(v, (np.integer, int, bool, np.bool_)):
            return float(v)
        if isinstance(v, dict):
            return {k: _conv(e) for k, e in v.items()}
        if isinstance(v, (list, tuple)):
            return [_conv(e) for e in v]
        return v
    payload = json.dumps(_conv(data), sort_keys=False, separators=(',', ':'))
    return hashlib.sha1(payload.encode('utf-8')).hexdigest()


class Scenario:
    """STUB: portar parameters.channelModel.Scenario (Vienna) -- enum uint32."""
    UMi = 1
    UMa = 2
    RMa = 3


class qd_layout:
    """STUB: portar qd_layout (Quadriga, biblioteca externa MATLAB; sem porte Python)."""
    def __init__(self, *args, **kwargs):
        raise NotImplementedError('Quadriga (qd_layout) não está disponível em Python.')


class qd_arrayant:
    """STUB: portar qd_arrayant (Quadriga, biblioteca externa MATLAB; sem porte Python)."""
    def __init__(self, *args, **kwargs):
        raise NotImplementedError('Quadriga (qd_arrayant) não está disponível em Python.')


class qd_track:
    """STUB: portar qd_track (Quadriga, biblioteca externa MATLAB; sem porte Python)."""
    def __init__(self, *args, **kwargs):
        raise NotImplementedError('Quadriga (qd_track) não está disponível em Python.')
