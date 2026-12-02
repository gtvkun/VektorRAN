"""Equivalente a scheduler.spectrumScheduler.DynamicTraffic (Vienna 5G SL Simulator).

Spectrum scheduling dinâmico baseado no tráfego dos usuários por tecnologia.
"""
from __future__ import annotations

import numpy as np

from .super import Super


class DynamicTraffic(Super):
    """Spectrum scheduling dinâmico por tráfego."""

    def __init__(self, params, attachedBS, sinrAverager):
        super().__init__(params, attachedBS, sinrAverager)

    def get_dl_traffic_per_sub(self):
        """Bits restantes no DL por sub-escalonador [nSub]."""
        nSub = len(self.schedulerSplitter)
        dlTrafficPerSub = np.zeros(nSub)

        users = list(self.attachedUsers)
        if len(users) == 0:
            return dlTrafficPerSub
        bitsPerUsers = np.array([u.trafficModel.nBitsQueue for u in users], dtype=float)

        userSplitters = list(self.attachedBS.get_network_element_splitter(users))
        for iSub in range(nSub):
            sel = np.array([s == self.schedulerSplitter[iSub] for s in userSplitters], dtype=bool)
            dlTrafficPerSub[iSub] = np.sum(bitsPerUsers[sel])
        return dlTrafficPerSub

    def update_rb_grid_mask_dl(self):
        """Divide o grid dinamicamente conforme o tráfego dos usuários."""
        self.rbGridMaskDL = np.zeros(self.rbGridMaskDL.shape, dtype=bool)
        nFreq, _, nSub = self.rbGridMaskDL.shape

        trafficPerSub = self.get_dl_traffic_per_sub()

        # full buffer -> tráfego infinito -> distribuição igual
        if np.any(np.isinf(trafficPerSub)):
            trafficPerSub = np.ones(trafficPerSub.shape)

        traffic = np.sum(trafficPerSub)
        if not traffic:
            initialRate = np.ones(nSub)
        else:
            initialRate = trafficPerSub / traffic

        biasedRate = initialRate * self.weights
        normRate = biasedRate / np.sum(biasedRate)
        subRate = np.floor(normRate * nFreq).astype(int)

        index = np.cumsum(subRate)
        index[-1] = nFreq
        index = np.concatenate([[0], index])
        # MATLAB: lower = index(1:end-1)+1; upper = index(2:end)
        lower0 = index[:-1]   # 0-based início
        upperEx = index[1:]   # fim exclusivo
        for iSub in range(nSub):
            self.rbGridMaskDL[lower0[iSub]:upperEx[iSub], :, iSub] = True
