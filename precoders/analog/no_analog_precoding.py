"""Equivalente a precoders.analog.NoAnalogPrecoding (Vienna 5G SL Simulator).

Sem precoder analógico: W_a é a identidade de tamanho nTX.
"""
from __future__ import annotations

import numpy as np

from .analog_precoder_superclass import AnalogPrecoderSuperclass


class NoAnalogPrecoding(AnalogPrecoderSuperclass):
    """Sem precoding analógico."""

    @staticmethod
    def calculate_precoder(Antenna):
        """Retorna eye(nTX) (nTX == nTXelements)."""
        return np.eye(int(Antenna.nTX))

    @staticmethod
    def check_config(antenna):
        """Verifica se nTXelements == nTX."""
        if antenna.nTXelements != antenna.nTX:
            raise ValueError('analogPRECODER:notEnoughAntenna - No analog precoder is chosen, but the number of '
                             'transmit RF chains is not equal to the number of transmit antenna elements.')
