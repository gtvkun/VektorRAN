"""Utilitários internos do pacote scheduler (sem equivalente direto no Vienna).

Convenção de índices de RB usada em TODO o pacote scheduler:
    Índices lineares de resource blocks (``assignedRBs``, resultados de
    ``find``) são **0-based em ordem Fortran (column-major)**, exatamente como
    o índice linear do MATLAB menos 1. Para um grid ``[nRBFreq x nRBTime]``,
    ``idx = iRBFreq + iRBTime * nRBFreq`` (ambos 0-based).

    Isso mantém a semântica do MATLAB de ``A(mask) = valores`` (preenchimento
    em ordem column-major) e de índices lineares aplicados a arrays 3-D
    (ex.: ``userAllocation`` [nRBFreq x nRBTime x nMU] ou ``estimatedCQI``
    [nRBFreq x nRBTime x nCW]), onde índices < nRBFreq*nRBTime caem na
    primeira "camada".

IDs de usuário: 0-based; o sentinela de "nenhum usuário" é ``-1`` (como no
Vienna). Por isso testes do tipo ``userAllocation > 0`` do MATLAB viraram
``userAllocation >= 0`` (equivalente a ``~= -1``).
"""
from __future__ import annotations

import numpy as np


def find_f(cond) -> np.ndarray:
    """Equivalente a ``find(cond)`` do MATLAB: índices lineares 0-based, ordem Fortran."""
    return np.flatnonzero(np.asarray(cond).ravel(order='F'))


def lin_get(arr: np.ndarray, idx):
    """Equivalente a ``arr(idx)`` com índice linear (0-based, ordem Fortran)."""
    idx = np.asarray(idx, dtype=int).reshape(-1)
    return arr[np.unravel_index(idx, arr.shape, order='F')]


def lin_set(arr: np.ndarray, idx, values) -> None:
    """Equivalente a ``arr(idx) = values`` com índice linear (0-based, ordem Fortran)."""
    idx = np.asarray(idx, dtype=int).reshape(-1)
    if idx.size == 0:
        return
    sub = np.unravel_index(idx, arr.shape, order='F')
    if arr.dtype == object and isinstance(values, (list, tuple)):
        values = to_obj_array(values)
    arr[sub] = values


def mask_set(arr: np.ndarray, mask, values) -> None:
    """Equivalente a ``arr(mask) = values`` do MATLAB (preenchimento column-major).

    ``mask`` pode ter menos dimensões que ``arr`` (ex.: máscara 2-D em array
    3-D), caso em que o MATLAB usa indexação linear sobre ``arr``.
    """
    lin_set(arr, find_f(mask), values)


def to_obj_array(values) -> np.ndarray:
    """Converte uma lista (ex.: de dicts ``{'W': ...}``) em array 1-D de objetos."""
    out = np.empty(len(values), dtype=object)
    for i, v in enumerate(values):
        out[i] = v
    return out


def obj_full(shape, factory) -> np.ndarray:
    """Array de objetos com um objeto novo (``factory()``) em cada posição."""
    out = np.empty(shape, dtype=object)
    for i in np.ndindex(*out.shape):
        out[i] = factory()
    return out


def field(s, name):
    """Acesso a campo de 'struct' MATLAB portado como dict ou objeto."""
    if isinstance(s, dict):
        return s[name]
    return getattr(s, name)


def call_or_attr(obj, snake: str, camel: str):
    """Lê método (snake_case) ou propriedade (camelCase) — tolera ambas as formas de porte."""
    for name in (snake, camel):
        if hasattr(obj, name):
            val = getattr(obj, name)
            return val() if callable(val) else val
    raise AttributeError(f'{type(obj).__name__} não tem {snake}/{camel}')


def mrdivide(B: np.ndarray, A: np.ndarray) -> np.ndarray:
    """Equivalente a ``B / A`` do MATLAB (resolve X*A = B)."""
    try:
        return np.linalg.solve(A.T, B.T).T
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(A.T, B.T, rcond=None)[0].T


def mldivide(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Equivalente a ``A \\ B`` do MATLAB (resolve A*X = B)."""
    try:
        return np.linalg.solve(A, B)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(A, B, rcond=None)[0]


def vecnorm(A: np.ndarray, axis: int = 0) -> np.ndarray:
    """Equivalente a ``vecnorm(A)`` (norma de cada coluna por padrão)."""
    return np.linalg.norm(A, axis=axis)


def nanargmax(x) -> int:
    """Equivalente a ``[~, i] = max(x)`` do MATLAB (ignora NaN, primeiro máximo)."""
    x = np.asarray(x, dtype=float).reshape(-1)
    if np.all(np.isnan(x)):
        return 0
    return int(np.nanargmax(x))


def db_to(db):
    """Equivalente a tools.dBto."""
    return 10.0 ** (np.asarray(db, dtype=float) / 10.0)
