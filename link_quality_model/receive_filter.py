"""Equivalente a linkQualityModel.ReceiveFilter (Vienna 5G SL Simulator).

Classe abstrata de filtros de recepção. As matrizes são "pagewise" como no
MATLAB: as dimensões de página ficam no final, i.e.
``F``: [nLayer x nRx x nPage...] e ``H``: [nRx x nTxElements x nPage...].
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from ._stubs import HiddenHandle


def pagemtimes(A, B):
    """Equivalente a ``pagemtimes(A, B)`` (páginas nas dimensões finais)."""
    A = np.asarray(A)
    B = np.asarray(B)
    if A.ndim < 2 or B.ndim < 2:
        return A * B
    return np.einsum("ij...,jk...->ik...", A, B)


class ReceiveFilter(HiddenHandle, ABC):
    """Filtro de recepção (abstrato)."""

    def __init__(self):
        # [nLayer x nRx x nPage]double matriz do filtro F
        self.F = 1

    @abstractmethod
    def calc(self, H, sinr=None):
        """Calcula o filtro.

        input:
            H:    [nRx x nTxElements x nPage]double canal efetivo
            sinr: [nLayer x nPage]double SINR por camada
        output:
            F:    [nLayer x nRx x nPage]double
        """

    def calc_power_fractions(self, H):
        """Coeficientes de fração de potência.

        output:
            xi:   [nLayer x 1 x nPage]double frações de potência inter-camada
            zeta: [nLayer x 1 x nPage]double frações de potência desejada
        """
        F = np.asarray(self.F)
        HeffSqu = np.abs(pagemtimes(F, H)) ** 2
        # zeta = diag(HeffSqu) por página; xi = soma da linha - diagonal
        diag = np.moveaxis(np.diagonal(HeffSqu, axis1=0, axis2=1), -1, 0)  # [nLayer x nPage...]
        zeta = diag[:, np.newaxis, ...]
        xi = (HeffSqu.sum(axis=1) - diag)[:, np.newaxis, ...]
        return xi, zeta

    def calc_noise_enhancement(self):
        """psi: [nLayer x 1 x nPage]double = sum(|F|^2, 2)."""
        return np.sum(np.abs(np.asarray(self.F)) ** 2, axis=1, keepdims=True)

    def calc_interference_enhancement(self, Hint):
        """theta: [nLayer x 1 x nPage]double = sum(|F*Hint|^2, 2)."""
        return np.sum(np.abs(pagemtimes(self.F, Hint)) ** 2, axis=1, keepdims=True)
