"""Equivalente a macroscopicPathlossModel.Rural (Vienna 5G SL Simulator)."""
import numpy as np

from parameters.constants import Constants
from .pathloss_model import PathlossModel


class Rural(PathlossModel):
    """Path loss para área rural — 3GPP TS 36.942, subcláusula 4.5.3 (Hata, UMTS900)."""

    def get_pathloss(self, frequencyGHz, distance2Dm, distance3Dm, userHeightm, antennaHeightm, *args):
        frequencyGHz = np.asarray(frequencyGHz, dtype=float)
        distance2Dm = np.asarray(distance2Dm, dtype=float)
        distance3Dm = np.asarray(distance3Dm, dtype=float)
        antennaHeightm = np.asarray(antennaHeightm, dtype=float)

        # frequência em MHz
        frequencyMHz = frequencyGHz * 1e3

        pathlossdB = (69.55 + 26.16 * np.log10(frequencyMHz)
                      - 13.82 * np.log10(antennaHeightm)
                      + (44.9 - 6.55 * np.log10(antennaHeightm)) * np.log10(distance2Dm * 1e-3)
                      - 4.78 * np.log10(frequencyMHz) ** 2 + 18.33 * np.log10(frequencyMHz) - 40.94)

        # path loss não pode ser menor que o de espaço livre
        FSPL = 20 * np.log10(4 * np.pi * distance3Dm * frequencyGHz * 1e9 / Constants.SPEED_OF_LIGHT())
        return np.maximum(pathlossdB, FSPL)
