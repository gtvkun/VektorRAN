"""Equivalente a macroscopicPathlossModel.Cost231 (Vienna 5G SL Simulator)."""
import warnings

import numpy as np

from .pathloss_model import PathlossModel


class Cost231(PathlossModel):
    """(Abstract) Path loss COST-Hata — COST 231 Capítulo 4.

    NLOS para macro-células grandes e pequenas (antena da BS acima dos telhados).
    Abstrata: get_pathloss não é implementado (herdado abstrato).
    """

    def __init__(self, distances2Dm, bsHeights, ueHeights, frequencyGHz):
        # [1x1]double fator de correção para prédios densos em dB
        # (0 dB suburbano, 3 dB urbano). Não é definido no construtor do
        # Vienna (fica [] no MATLAB) — aqui fica None.
        self.CdB = None

        self.ueHeights = np.asarray(ueHeights, dtype=float)
        self.bsHeights = np.asarray(bsHeights, dtype=float)

        # conversão de unidades
        self.frequencyArrayMHz = np.asarray(frequencyGHz, dtype=float) * 1e3
        self.distanceskm = np.asarray(distances2Dm, dtype=float) / 1e3

        self._check_parameters()

    def _check_parameters(self):
        """Verifica a faixa de validade dos parâmetros (privado no Vienna)."""
        if np.any(self.frequencyArrayMHz < 1500) or np.any(self.frequencyArrayMHz > 2000):
            warnings.warn('warning:frequency - The frequency is out of the scope of this model. '
                          'Cost231 pathloss model is defined for frequencies in the range of 1.5 GHz to 2 GHz.')
        if np.any(self.bsHeights < 30) or np.any(self.bsHeights > 200):
            warnings.warn('warning:BSheight - The BS antenna height is out of the scope of this model. '
                          'Cost231 pathloss model is defined for BS heights in the range of 30 m to 200 m.')
        if np.any(self.ueHeights < 1) or np.any(self.ueHeights > 10):
            warnings.warn('warning:UEheight - The UE height is out of the scope of this model. '
                          'Cost231 pathloss model is defined for user heights in the range of 1 m to 10 m.')
        if np.any(self.distanceskm < 1) or np.any(self.distanceskm > 20):
            warnings.warn('warning:distance2D - The distance between UE and BS antenna is out of the scope '
                          'of this model. Cost231 pathloss model is defined for BS-user distances in the '
                          'range of 1 km to 20 km.')

    def model_pathloss(self):
        """Path loss para cenários macro urbano e suburbano (modelPathloss)."""
        a = ((1.1 * np.log10(self.frequencyArrayMHz) - 0.7) * self.ueHeights
             - (1.56 * np.log10(self.frequencyArrayMHz) - 0.8))
        return (46.3 + 33.9 * np.log10(self.frequencyArrayMHz)
                - 13.82 * np.log10(self.bsHeights) - a
                + (44.9 - 6.55 * np.log10(self.bsHeights)) * np.log10(self.distanceskm)
                + self.CdB)
