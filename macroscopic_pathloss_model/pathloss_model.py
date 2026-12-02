"""Equivalente a macroscopicPathlossModel.PathlossModel (Vienna 5G SL Simulator)."""
from abc import ABC, abstractmethod

import numpy as np

from parameters.constants import Constants


class PathlossModel(ABC):
    """Superclasse de todos os modelos de path loss.

    Define get_pathloss e funções usadas por vários modelos.
    Entradas vetoriais [1 x nLinks] do MATLAB viram arrays numpy 1D.
    """

    @abstractmethod
    def get_pathloss(self, frequencyGHz, distance2Dm, distance3Dm, userHeightm, antennaHeightm, *args):
        """Retorna array de path losses (dB) para um conjunto de links.

        input:
            frequencyGHz:   [nLinks] frequência em GHz
            distance2Dm:    [nLinks] distância UE-BS no solo em m
            distance3Dm:    [nLinks] distância UE-BS em m
            userHeightm:    [nLinks] altura do usuário em m
            antennaHeightm: [nLinks] altura da antena em m
            *args:          (d1, d2, L, Ae, amp, FHdist) — presentes na
                            assinatura abstrata do Vienna, não usados.
        output:
            pathlossdB: [nLinks] path loss de cada link em dB
        """

    @staticmethod
    def get_distance_break_point(frequencyGHz, userHeightm, baseStationHeightm, environmentHeight):
        """Distância de breakpoint (3GPP TR 38.901 Tabela 7.4.1-1, Nota 1).

        Equivalente a getdistanceBreakPoint.
        """
        effectiveBSheight = np.asarray(baseStationHeightm, dtype=float) - environmentHeight
        effectiveUserHeight = np.asarray(userHeightm, dtype=float) - environmentHeight
        return (4 * effectiveBSheight * effectiveUserHeight
                * np.asarray(frequencyGHz, dtype=float) * 1e9 / Constants.SPEED_OF_LIGHT())

    @staticmethod
    def get_default_scalar_element():
        """Equivalente a getDefaultScalarElement (usado para arrays heterogêneos no MATLAB)."""
        from .free_space import FreeSpace
        return FreeSpace(0)
