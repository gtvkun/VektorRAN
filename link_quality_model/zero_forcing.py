"""Equivalente a linkQualityModel.ZeroForcing (Vienna 5G SL Simulator).

Calcula a fração de potência de sinal zeta, a interferência inter-camada xi
e o filtro de recepção para um receptor zero forcing.
"""
from __future__ import annotations

import numpy as np

from .link_quality_model import LinkQualityModel, _get_H, _get_W, _index2, _mtimes
from .zero_forcing_filter import mldivide


class ZeroForcing(LinkQualityModel):
    """Modelo de qualidade de enlace com receptor ZF."""

    def __init__(self, params, resourceGrid, antennaBsMapper=None):
        super().__init__(params, resourceGrid, antennaBsMapper)

    def set_receive_filter(self):
        """Calcula receiveFilter = pseudo-inversa do canal efetivo HW.

        Um filtro [nLayer x nRX] por RB escalonado e transmissor desejado.
        receiveFilter: [nLayer x nRX x nRBscheduled x nDes]
        NOTE: short block fading e várias SINRs por RB não implementados.
        """
        nRX = self.receiver.nRX
        nDes = self.nDes
        self.receiveFilter = np.ones((self.nLayer, nRX, self.nRBscheduled, nDes), dtype=complex)

        desH = [ch for ch, d in zip(self.channel, self.desired) if d]
        desW = self.receiver.scheduling.DL.precoder
        desWa = [t for t, d in zip(self.transmitter, self.desired) if d]

        timeH = 0  # uma realização de canal por slot
        eye = np.eye(nRX)

        for iDes in range(nDes):
            for iRB in range(self.nRBscheduled):
                iFreq = int(self.indexRBFreq[iRB])
                # canal efetivo [nRX x nLayer]
                HW = _mtimes(_get_H(desH[iDes])[:, :, timeH, iFreq], desWa[iDes].W_a,
                             _get_W(_index2(desW, iRB, iDes)))
                # F = HW \ eye(nRX)  [nLayer x nRX]
                self.receiveFilter[:, :, iRB, iDes] = mldivide(HW, eye)

    def get_inter_layer_interference(self):
        """xi: ZF cancela totalmente a interferência inter-camada (zeros)."""
        return np.zeros((self.nLayer, self.nRBscheduled, self.nDes))

    def get_signal_power_fraction(self):
        """zeta: toda a potência é sinal para ZF (uns)."""
        return np.ones((self.nLayer, self.nRBscheduled, self.nDes))
