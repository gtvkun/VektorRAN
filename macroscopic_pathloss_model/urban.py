"""Equivalente a macroscopicPathlossModel.Urban (Vienna 5G SL Simulator)."""
import numpy as np

from parameters.constants import Constants
from .pathloss_model import PathlossModel


class Urban(PathlossModel):
    """Path loss veicular urbano fora do núcleo de prédios altos.

    3GPP TS 36.942 subcláusula 4.5.2 / TR 101 110 V3.2.0 B.1.8.3.
    """

    def __init__(self, averageBuildingHeights):
        # [1x1]double altura média dos prédios em m
        self.averageBuildingHeights = averageBuildingHeights
        # (SetAccess = private) diferença de altura prédio-UE em m
        self.deltaHm = 10.5

    def get_pathloss(self, frequencyGHz, distance2Dm, distance3Dm, userHeightm, antennaHeightm, *args):
        frequencyGHz = np.asarray(frequencyGHz, dtype=float)
        distance2Dm = np.asarray(distance2Dm, dtype=float)
        distance3Dm = np.asarray(distance3Dm, dtype=float)
        antennaHeightm = np.asarray(antennaHeightm, dtype=float)

        frequencyMHz = frequencyGHz * 1e3

        # altura da antena acima do telhado médio
        BSheightsFromRooftop = antennaHeightm - self.averageBuildingHeights

        pathlossdB = (40 * (1 - 4e-3 * BSheightsFromRooftop) * np.log10(distance2Dm * 1e-3)
                      - 18 * np.log10(BSheightsFromRooftop) + 21 * np.log10(frequencyMHz) + 80)

        # path loss não pode ser menor que o de espaço livre
        FSPL = 20 * np.log10(4 * np.pi * distance3Dm * frequencyGHz * 1e9 / Constants.SPEED_OF_LIGHT())
        return np.maximum(pathlossdB, FSPL)
