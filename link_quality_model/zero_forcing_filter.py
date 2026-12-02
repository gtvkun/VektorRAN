"""Equivalente a linkQualityModel.ZeroForcingFilter (Vienna 5G SL Simulator)."""
from __future__ import annotations

import numpy as np

from .receive_filter import ReceiveFilter


def mldivide(A, B):
    """Equivalente aproximado a ``A \\ B`` do MATLAB.

    Matriz quadrada: solve (como o MATLAB, via LU). Não quadrada: mínimos
    quadrados. NOTE: para sistemas subdeterminados o MATLAB retorna uma
    solução "básica" e não a de norma mínima retornada por lstsq.
    """
    A = np.asarray(A)
    B = np.asarray(B)
    if A.ndim == 0 or A.size == 1:
        return B / A.reshape(())
    if A.shape[0] == A.shape[1]:
        try:
            return np.linalg.solve(A, B)
        except np.linalg.LinAlgError:
            return np.linalg.lstsq(A, B, rcond=None)[0]
    return np.linalg.lstsq(A, B, rcond=None)[0]


class ZeroForcingFilter(ReceiveFilter):
    """Filtro zero-forcing (pseudo-inversa página a página)."""

    def calc(self, H, sinr=None):
        """F(:,:,i) = H(:,:,i) \\ eye(nRx).

        input:
            H: [nRx x nTxElements x nRB...]double canal efetivo
        output:
            F: [nTxElements x nRx x nRB...]double
        """
        H = np.asarray(H)
        sH = H.shape
        nRx, nTx = sH[0], sH[1]
        pages = sH[2:]
        Hp = H.reshape(nRx, nTx, -1)
        nPage = Hp.shape[2]
        dtype = np.result_type(Hp.dtype, float)
        F = np.zeros((nTx, nRx, nPage), dtype=dtype)
        eye = np.eye(nRx)
        for i in range(nPage):
            F[:, :, i] = mldivide(Hp[:, :, i], eye)
        F = F.reshape((nTx, nRx) + pages)
        self.F = F
        return F

    def calc_power_fractions(self, H=None):
        """Versão simplificada para ZF: zeta = 1, xi = 0.

        output:
            xi, zeta: [nLayer x 1 x nRB...]double
        """
        s = list(np.shape(self.F))
        if len(s) < 2:
            s = s + [1] * (2 - len(s))
        s[1] = 1
        zeta = np.ones(s)
        xi = np.zeros(s)
        return xi, zeta
