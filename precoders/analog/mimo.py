"""Equivalente a precoders.analog.MIMO (Vienna 5G SL Simulator).

Precoder analógico para full-dimension MIMO. Segue o mapeamento de portas de
antena do 3GPP TR 38.901, seção 7.3.1.
"""
from __future__ import annotations

import warnings

import numpy as np

from .analog_precoder_superclass import AnalogPrecoderSuperclass


class MIMO(AnalogPrecoderSuperclass):
    """Precoder analógico MIMO."""

    @staticmethod
    def calculate_precoder(Antenna):
        """Retorna W_a [nTXelements x nTX] complexo."""
        # modelo legado para arrays 1-D
        k = np.arange(Antenna.nV)  # (1:nV)-1
        w = 1 / np.sqrt(Antenna.nTXelements) * np.exp(
            -1j * k * 2 * np.pi * np.cos(np.deg2rad(Antenna.elevation + Antenna.elevationOffset)) * Antenna.dV)
        w = w.reshape(1, -1)  # [1 x nV]

        # repete para preencher todas as colunas do array
        w = np.tile(w, (1, int(Antenna.nH // Antenna.nTX)))

        # repete o mapeamento para todas as cadeias de RF: kron(eye(nTX), w')
        W_a = np.kron(np.eye(int(Antenna.nTX)), w.conj().T)

        # repete para todos os painéis
        W_a = np.tile(W_a, (int(Antenna.nPV * Antenna.nPH), 1))
        return W_a

    @staticmethod
    def check_config(antenna):
        """Verifica se precoder e antena são compatíveis."""
        if antenna.nTXelements < 1:
            raise ValueError('analogPRECODER:noAntenna - No transmit antenna elements are set.')

        if antenna.nTXelements == 1:
            warnings.warn('analogPRECODER:oneAntenna - The beamforming MIMO analog precoder is chosen in '
                          'combination with one transmit antenna element. The analog precoder will return 1.')

        if antenna.nH % antenna.nTX:
            raise ValueError('antannaArray:columns - The analog precoder maps the RF chains to the antenna element '
                             'columns of each panel. The number of columns per panel nH needs to be a multiple of '
                             'the number of RF chains nTX.')

        if antenna.nTXelements < antenna.nTX:
            raise ValueError('analogPrecoder:setting - The number of transmit RF chains nTX is larger than the '
                             'number of transmit antenna elements. The analog precoder can not map several RF '
                             'chains to the same antenna element.')
