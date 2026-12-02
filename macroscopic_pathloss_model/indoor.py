"""Equivalente a macroscopicPathlossModel.Indoor (Vienna 5G SL Simulator)."""
import numpy as np

from .cost231_indoor import Cost231Indoor
from ._stubs import to_db


class Indoor(Cost231Indoor):
    """Path loss indoor (pico/small cells) — 3GPP TR 25.952 V5.2.0, derivado do COST 231 Indoor."""

    def __init__(self):
        super().__init__()
        # sobrescreve parâmetros padrão da superclasse
        self.L0 = 37
        self.n = 2

    def get_pathloss(self, frequencyGHz, distance2Dm, distance3Dm, userHeightm=None, antennaHeightm=None, *args):
        # path loss sem perda de parede
        return self.L0 + self.n * to_db(np.asarray(distance3Dm, dtype=float))
