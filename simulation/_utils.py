"""Utilitários internos do pacote simulation (não existem no Vienna).

Concentram a tradução de construções MATLAB que aparecem repetidamente
no núcleo da simulação (structs, cópias de handle objects, isempty, ...).
"""
from __future__ import annotations

import copy
from types import SimpleNamespace
from typing import Any

import numpy as np


class Struct(SimpleNamespace):
    """Equivalente a um ``struct`` MATLAB.

    Aceita acesso por atributo (``s.DL``) e por chave (``s["DL"]``), para
    ser compatível tanto com código que trata structs como
    ``SimpleNamespace`` quanto como ``dict``.
    """

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)

    def __setitem__(self, key: str, value: Any) -> None:
        setattr(self, key, value)

    def __contains__(self, key: str) -> bool:
        return hasattr(self, key)

    def keys(self):
        return vars(self).keys()

    def items(self):
        return vars(self).items()


def dl(obj: Any) -> Any:
    """Retorna o campo ``DL`` de um struct de outro pacote (dict ou atributo)."""
    if isinstance(obj, dict):
        return obj["DL"]
    return obj.DL


def set_dl(obj: Any, value: Any) -> None:
    """Seta o campo ``DL`` de um struct de outro pacote (dict ou atributo)."""
    if isinstance(obj, dict):
        obj["DL"] = value
    else:
        obj.DL = value


def copy_handle(obj: Any) -> Any:
    """Equivalente a ``tools.HiddenHandle.copy``.

    O ``copy`` do Vienna copia recursivamente todas as propriedades que são
    objetos (exceto enumerações), ou seja, é uma cópia profunda. Se o objeto
    portado já tiver um método ``copy()`` ele é usado; senão ``deepcopy``.
    """
    method = getattr(obj, "copy", None)
    if callable(method) and not isinstance(obj, (np.ndarray, list, dict)):
        return method()
    return copy.deepcopy(obj)


def isempty(x: Any) -> bool:
    """Equivalente a ``isempty`` do MATLAB."""
    if x is None:
        return True
    if isinstance(x, np.ndarray):
        return x.size == 0
    if isinstance(x, (list, tuple, str, dict)):
        return len(x) == 0
    return False


def as_list(x: Any) -> list:
    """Converte escalar/array/lista de objetos em lista (concatenação ``[a, b]``)."""
    if x is None:
        return []
    if isinstance(x, list):
        return x
    if isinstance(x, (tuple, np.ndarray)):
        return list(x)
    return [x]


def size2(x: Any) -> int:
    """Equivalente a ``size(x, 2)`` (vetores 1-D são tratados como linha)."""
    a = np.asarray(x)
    if a.ndim == 0:
        return 1
    if a.ndim == 1:
        return a.shape[0]
    return a.shape[1]


def hcat(a: Any, b: Any) -> Any:
    """Equivalente a ``[a, b]`` (concatenação horizontal) para arrays numéricos."""
    if isempty(a):
        return None if b is None else np.array(b, copy=True)
    if isempty(b):
        return a
    a = np.asarray(a)
    b = np.asarray(b)
    if a.ndim <= 1 and b.ndim <= 1:
        return np.concatenate([np.atleast_1d(a), np.atleast_1d(b)])
    return np.concatenate([np.atleast_2d(a), np.atleast_2d(b)], axis=1)


def cell2mat(cells: np.ndarray) -> Any:
    """Equivalente a ``cell2mat`` para uma célula 2-D.

    Se todas as entradas forem numéricas, concatena ao longo das dimensões
    1 (linhas) e 2 (colunas), como no MATLAB. Caso contrário (ex.: structs),
    retorna o próprio array de objetos (equivalente a um struct array).
    """
    cells = np.asarray(cells, dtype=object)
    if cells.ndim == 1:
        cells = cells.reshape(-1, 1)
    numeric = all(
        isinstance(c, (np.ndarray, int, float, complex, np.number, bool))
        for c in cells.flat
    )
    if not numeric:
        return cells
    rows = []
    for r in range(cells.shape[0]):
        row = [np.atleast_2d(np.asarray(c)) for c in cells[r, :]]
        rows.append(np.concatenate(row, axis=1))
    return np.concatenate(rows, axis=0)
