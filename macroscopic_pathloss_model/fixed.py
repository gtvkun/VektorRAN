"""Equivalente a macroscopicPathlossModel.Fixed (Vienna 5G SL Simulator)."""
import numpy as np

from .pathloss_model import PathlossModel


class Fixed(PathlossModel):
    """Sempre retorna o path loss fixo (dB) para cada link."""

    def __init__(self, fixedPathlossdB):
        # [1x1]double path loss fixo do link direto em dB
        self.fixedPathlossdB = fixedPathlossdB

    def get_pathloss(self, frequencyGHz, distance2Dm, distance3Dm=None, userHeightm=None, antennaHeightm=None, *args):
        return self.fixedPathlossdB * np.ones(np.shape(distance2Dm))
