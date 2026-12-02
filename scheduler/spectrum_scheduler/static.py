"""Equivalente a scheduler.spectrumScheduler.Static (Vienna 5G SL Simulator).

Spectrum scheduling estático baseado em pesos: a máscara é definida uma
única vez (no construtor) e mantida.
"""
from __future__ import annotations

import numpy as np

from .super import Super


class Static(Super):
    """Spectrum scheduling estático."""

    def __init__(self, params, attachedBS, sinrAverager):
        super().__init__(params, attachedBS, sinrAverager)
        # máscaras definidas uma vez no início
        self.update_rb_grid_mask_dl()
        # repassa aos sub-escalonadores
        self._forward_masks()

    def update_sub_rb_grids(self):
        """Com Static esta função não faz nada."""

    def update_rb_grid_mask_dl(self):
        """Divide o grid estaticamente conforme os pesos."""
        nFreq, _, nSub = self.rbGridMaskDL.shape
        self.rbGridMaskDL = np.zeros(self.rbGridMaskDL.shape, dtype=bool)

        subRate = np.floor(self.weights * nFreq).astype(int)
        index = np.cumsum(subRate)

        # MATLAB: lower = [1, index(1:end-1)+1]; upper = [index(1:end-1), nFreq]
        lower0 = [0] + list(index[:-1])          # 0-based início
        upperEx = list(index[:-1]) + [nFreq]     # fim exclusivo
        for iSub in range(nSub):
            self.rbGridMaskDL[lower0[iSub]:upperEx[iSub], :, iSub] = True
