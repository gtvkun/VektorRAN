"""Equivalente a macroscopicPathlossModel.UrbanMicroCost (Vienna 5G SL Simulator)."""
import numpy as np

from .cost231_wi import Cost231WI


class UrbanMicroCost(Cost231WI):
    """Micro-célula urbana — TR 125 996 V6.1.0 (COST 231 Walfisch-Ikegami simplificado).

    Prédios 12 m, separação 50 m, rua 25 m, orientação 30 graus, centro metropolitano.
    """

    def __init__(self, isLOS):
        streetOrientation = 30
        buildingSeperationM = 50
        streetWidthM = 25
        buildingHeightM = 12
        isUrban = True
        super().__init__(streetOrientation, buildingSeperationM, streetWidthM, buildingHeightM, isUrban)
        # [1x1]double altura da BS / do UE definidas pelo padrão
        self.bsHeight = 12.5
        self.ueHeight = 1.5
        # [1x1]logical modelo aplicado a links LOS (True) ou NLOS (False)
        self.isLOS = isLOS

    def get_pathloss(self, frequencyGHz, distance2Dm, distance3Dm, userHeightm, antennaHeightm, *args):
        frequencyMHz = np.asarray(frequencyGHz, dtype=float) * 1e3
        if self.isLOS:
            return self.los_wi_pathloss(distance2Dm, frequencyMHz)
        return self.nlos_wi_pathloss(distance2Dm, frequencyMHz, antennaHeightm, userHeightm)
