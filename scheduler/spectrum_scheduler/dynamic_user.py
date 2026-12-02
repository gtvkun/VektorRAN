"""Equivalente a scheduler.spectrumScheduler.DynamicUser (Vienna 5G SL Simulator).

Spectrum scheduling dinâmico baseado no número de usuários associados por
tecnologia.
"""
from __future__ import annotations

import numpy as np

from .super import Super


class DynamicUser(Super):
    """Spectrum scheduling dinâmico por número de usuários."""

    def __init__(self, params, attachedBS, sinrAverager):
        super().__init__(params, attachedBS, sinrAverager)

    def update_rb_grid_mask_dl(self):
        """Divide o grid conforme o número de usuários em cada tecnologia."""
        self.rbGridMaskDL = np.zeros(self.rbGridMaskDL.shape, dtype=bool)
        nFreq, _, nSub = self.rbGridMaskDL.shape

        nUserPerSub = self.get_n_users_per_sub_dl()
        nUser = np.sum(nUserPerSub)
        if not nUser:
            initialRate = np.ones(nSub)  # distribuição igual
        else:
            initialRate = nUserPerSub / nUser

        # ponderação para dar prioridade
        biasedRate = initialRate * self.weights
        normRate = biasedRate / np.sum(biasedRate)
        subRate = np.floor(normRate * nFreq).astype(int)
        index = np.cumsum(subRate)

        # MATLAB: lower = [1, index(1:end-1)]; upper = [index(1:end-1)-1, nFreq]
        lower0 = [0] + list(index[:-1] - 1)      # 0-based início
        upperEx = list(index[:-1] - 1) + [nFreq]  # fim exclusivo
        for iSub in range(nSub):
            self.rbGridMaskDL[max(lower0[iSub], 0):upperEx[iSub], :, iSub] = True
