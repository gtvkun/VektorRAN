"""Equivalente a macroscopicPathlossModel.Cost231Hata (Vienna 5G SL Simulator)."""
import numpy as np

from .pathloss_model import PathlossModel


class Cost231Hata(PathlossModel):
    """(Abstract) Path loss COST-Hata — COST 231 Capítulo 4, p. 135.

    Para macro-células (antena acima dos telhados). Não usar para micro-células.
    """

    def __init__(self, CdB):
        self.limitFrequency = [1500, 2000]
        self.limitAntHeight = [30, 200]
        self.limitUEHeight = [1, 10]
        self.limitDistance2D = [1E3, 20E3]
        # [1x1]double fator de correção para prédios densos em dB
        # (0 dB suburbano, 3 dB urbano)
        self.CdB = CdB

    def hata_pathloss(self, distanceskm, bsHeights, ueHeights, frequencyArrayMHz):
        """Path loss Hata (HataPathloss) para cenários macro urbano/suburbano.

        input:
            distanceskm:       [nLinks] distância 2D usuário-BS em km
            bsHeights:         [nLinks] altura da antena da BS em m
            ueHeights:         [nLinks] altura do usuário em m
            frequencyArrayMHz: frequência em MHz
        """
        distanceskm = np.asarray(distanceskm, dtype=float)
        bsHeights = np.asarray(bsHeights, dtype=float)
        ueHeights = np.asarray(ueHeights, dtype=float)
        frequencyArrayMHz = np.asarray(frequencyArrayMHz, dtype=float)

        a = (1.1 * np.log10(frequencyArrayMHz) - 0.7) * ueHeights - (1.56 * np.log10(frequencyArrayMHz) - 0.8)

        return (46.3 + 33.9 * np.log10(frequencyArrayMHz)
                - 13.82 * np.log10(bsHeights) - a
                + (44.9 - 6.55 * np.log10(bsHeights)) * np.log10(distanceskm)
                + self.CdB)
