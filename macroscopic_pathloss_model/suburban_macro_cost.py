"""Equivalente a macroscopicPathlossModel.SuburbanMacroCost (Vienna 5G SL Simulator)."""
import numpy as np

from .cost231_hata import Cost231Hata


class SuburbanMacroCost(Cost231Hata):
    """Path loss macro suburbano — COST-Hata (COST 231 Cap. 4), parâmetros TR 25.952 V5.2.0."""

    def __init__(self):
        Cdb = 0
        super().__init__(Cdb)

    def get_pathloss(self, frequencyGHz, distance2Dm, distance3Dm, userHeightm, antennaHeightm, *args):
        # path loss sem perda de parede
        return self.hata_pathloss(np.asarray(distance2Dm, dtype=float) * 1e-3, antennaHeightm,
                                  userHeightm, np.asarray(frequencyGHz, dtype=float) * 1e3)
