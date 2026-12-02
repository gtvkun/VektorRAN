"""Equivalente a scheduler.spectrumScheduler.None (Vienna 5G SL Simulator).

Sem spectrum scheduling dinâmico: os recursos dos sub-escalonadores
interferem totalmente entre si.

NOTA: a classe chama-se ``None_`` porque ``None`` é palavra reservada em Python.
"""
from __future__ import annotations

import numpy as np

from .super import Super


class None_(Super):
    """Sem spectrum scheduling (scheduler.spectrumScheduler.None)."""

    def __init__(self, params, attachedBS, sinrAverager):
        super().__init__(params, attachedBS, sinrAverager)

    def update_sub_rb_grids(self):
        """Com None esta função não faz nada."""

    def update_rb_grid_mask_dl(self):
        """Máscara toda verdadeira."""
        self.rbGridMaskDL = np.ones(self.rbGridMaskDL.shape, dtype=bool)
