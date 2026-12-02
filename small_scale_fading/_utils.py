"""Auxiliares internos de semântica MATLAB para small_scale_fading.

Não existe equivalente direto no Vienna; concentra conversões que se repetem
(geração aleatória em ordem column-major, round do MATLAB, acesso a structs).
"""
from types import SimpleNamespace

import numpy as np


def mrand(*shape):
    """rand(shape) do MATLAB: preenche em ordem column-major (order='F').

    Com o mesmo estado do Mersenne Twister, ``np.random.rand`` gera a mesma
    sequência de ``rand`` do MATLAB; preencher em ordem F mantém o mesmo
    mapeamento valor -> posição.
    """
    n = int(np.prod(shape)) if len(shape) else 1
    return np.reshape(np.random.rand(n), shape, order='F')


def mrandn(*shape, dtype=float):
    """randn(shape) do MATLAB (ordem column-major)."""
    n = int(np.prod(shape)) if len(shape) else 1
    return np.reshape(np.random.randn(n), shape, order='F').astype(dtype, copy=False)


def mrandi(imax, shape):
    """randi(imax, shape) do MATLAB: inteiros uniformes em [1, imax]."""
    n = int(np.prod(shape))
    return np.reshape(np.random.randint(1, imax + 1, size=n), shape, order='F')


def mround(x, n=0):
    """round do MATLAB (meio para longe de zero), com n casas decimais."""
    x = np.asarray(x, dtype=float)
    f = 10.0 ** n
    return np.sign(x) * np.floor(np.abs(x) * f + 0.5) / f


def sind(x):
    return np.sin(np.asarray(x) * (np.pi / 180))


def cosd(x):
    return np.cos(np.asarray(x) * (np.pi / 180))


def acosd(x):
    # MATLAB devolveria complexo para |x| > 1 (erro de arredondamento);
    # aqui fazemos clip, que equivale à parte real desse resultado.
    if np.iscomplexobj(x):
        return np.rad2deg(np.arccos(x))
    return np.rad2deg(np.arccos(np.clip(x, -1.0, 1.0)))


def getf(s, name, default=None):
    """Acessa campo de struct portado como objeto, dict ou SimpleNamespace."""
    if isinstance(s, dict):
        return s.get(name, default)
    return getattr(s, name, default)


def as_list(x):
    """Converte array de objetos MATLAB (lista, tupla, objeto único) em lista."""
    if x is None:
        return []
    if isinstance(x, (list, tuple)):
        return list(x)
    if isinstance(x, np.ndarray):
        return list(x.ravel())
    return [x]


def flatten_antennas(base_station_list):
    """Equivale a ``cat(2, baseStationList.antennaList)``."""
    out = []
    for bs in as_list(base_station_list):
        out.extend(as_list(bs.antennaList))
    return out


def get_scenario_params(channel_model_parameters):
    """scenParams{k} = scenarioParameters{k, uint32(scen)} para k = 1..3.

    Aceita ``scenarioParameters`` como array numpy de objetos [3 x nScen] ou
    lista de listas ``[linkType][scen-1]``. Retorna lista de 3 elementos
    (LOS, NLOS, O2I) -- índice 0-based.
    """
    scen = int(channel_model_parameters.scenario)
    sp = channel_model_parameters.scenarioParameters
    if isinstance(sp, np.ndarray):
        return [sp[k, scen - 1] for k in range(3)]
    return [sp[k][scen - 1] for k in range(3)]


def struct(**kwargs):
    return SimpleNamespace(**kwargs)
