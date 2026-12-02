"""Equivalente a macroscopicPathlossModel.RuralMacro5G (Vienna 5G SL Simulator)."""
import numpy as np

from parameters.constants import Constants
from .pathloss_model import PathlossModel


class RuralMacro5G(PathlossModel):
    """Cenário RMa — 3GPP TR 38.901.

    Faixas: f 0.5-30 GHz, hUT 1-20 m, hBS 10-150 m, h prédio 5-50 m,
    largura de rua 5-50 m, d2D 10-5000 m.
    """

    def __init__(self, streetWidth, averageBuildingHeight, isLOS):
        # [1x1]double largura média da rua
        self.streetWidthm = streetWidth
        # [1x1]double altura média dos prédios em m
        self.averageBuildingHeightm = averageBuildingHeight
        # [1x1]logical modelo usado em cenário LOS
        self.isLOS = isLOS

    def get_pathloss(self, frequencyGHz, distancesInMeter2D, distancesInMeter3D, UEantennaHeightm, BSantennaHeightm,
                     *args):
        pathlossdB = self.get_los_pathloss(frequencyGHz, distancesInMeter2D, distancesInMeter3D,
                                           UEantennaHeightm, BSantennaHeightm)
        if not self.isLOS:
            pathlossNLOSdB = self.get_nlos_pathloss(frequencyGHz, distancesInMeter3D, UEantennaHeightm,
                                                    BSantennaHeightm)
            pathlossdB = np.maximum(pathlossdB, pathlossNLOSdB)
        return pathlossdB

    def get_nlos_pathloss(self, frequencyGHz, distancesInMeter3D, UEantennaHeightm, BSantennaHeightm):
        """Path loss NLOS (getNLOSpathloss)."""
        frequencyGHz = np.asarray(frequencyGHz, dtype=float)
        distancesInMeter3D = np.asarray(distancesInMeter3D, dtype=float)
        UEantennaHeightm = np.asarray(UEantennaHeightm, dtype=float)
        BSantennaHeightm = np.asarray(BSantennaHeightm, dtype=float)
        h = self.averageBuildingHeightm
        W = self.streetWidthm

        return (161.04 - 7.1 * np.log10(W)
                + 7.5 * np.log10(h)
                - (24.37 - 3.7 * (h / BSantennaHeightm) ** 2) * np.log10(BSantennaHeightm)
                + (43.42 - 3.1 * np.log10(BSantennaHeightm)) * (np.log10(distancesInMeter3D) - 3)
                + 20 * np.log10(frequencyGHz)
                - (3.2 * (np.log10(11.75 * UEantennaHeightm)) ** 2 - 4.97))

    def get_los_pathloss(self, frequencyGHz, distancesInMeter2D, distancesInMeter3D, UEantennaHeightm,
                         BSantennaHeightm):
        """Path loss LOS (getLOSpathloss)."""
        frequencyGHz, distancesInMeter2D, distancesInMeter3D, UEantennaHeightm, BSantennaHeightm = (
            np.array(a, dtype=float) for a in np.broadcast_arrays(
                frequencyGHz, distancesInMeter2D, distancesInMeter3D, UEantennaHeightm, BSantennaHeightm))
        h = self.averageBuildingHeightm

        # breakpoint RMa — Tabela 7.4.1-1, Nota 5 (um por portadora)
        distanceBreakPoint = (2 * np.pi * BSantennaHeightm * UEantennaHeightm * frequencyGHz * 1e9
                              / Constants.SPEED_OF_LIGHT())
        # indBp ... distância 2D maior que o breakpoint
        indBp = distancesInMeter2D > distanceBreakPoint

        # dL1 ... distância válida para PL1
        dL1 = distancesInMeter3D.copy()
        dL1[indBp] = distanceBreakPoint[indBp]

        # path loss antes do breakpoint
        pathlossdB = (20 * np.log10(40 * np.pi * dL1 * frequencyGHz / 3)
                      + min(0.03 * h ** 1.72, 10) * np.log10(dL1)
                      - min(0.044 * h ** 1.72, 14.77) + 0.002 * np.log10(h) * dL1)

        # path loss após o breakpoint
        pathlossdB[indBp] = pathlossdB[indBp] + 40 * np.log10(distancesInMeter3D[indBp]
                                                               / distanceBreakPoint[indBp])
        return pathlossdB

    @staticmethod
    def get_los(distancesInMeter2D, nLinks):
        """Probabilidade LOS da tabela 7.4.2-1 (getLOS)."""
        LOS_prob = np.minimum(np.exp(-(np.asarray(distancesInMeter2D, dtype=float) - 10) / 1000), 1)
        return LOS_prob >= np.random.rand(nLinks)
