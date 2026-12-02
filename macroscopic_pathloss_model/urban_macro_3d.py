"""Equivalente a macroscopicPathlossModel.UrbanMacro3D (Vienna 5G SL Simulator)."""
import numpy as np

from .super_3d import Super3D


class UrbanMacro3D(Super3D):
    """UMa 3D — 3GPP TR 36.873 V12.0.0 (2-6 GHz)."""

    def __init__(self, streetWidth, averageBuildingHeight, isLOS, isIndoors):
        super().__init__(isLOS, isIndoors)
        # [1x1]double largura da rua em m (só NLOS)
        self.streetWidthm = streetWidth
        # [1x1]double altura média dos prédios em m
        self.averageBuildingHeightm = averageBuildingHeight

    def get_pathloss(self, frequencyGHz, distancesInMeter2D, distancesInMeter3D, UEantennaHeightm, BSantennaHeightm,
                     *args):
        distancesInMeter2D = np.atleast_1d(np.asarray(distancesInMeter2D, dtype=float))
        nLinks = distancesInMeter2D.shape[-1]
        indoorPathLoss = np.zeros(nLinks)
        distanceOutdoor = distancesInMeter2D

        if self.isIndoor:
            distanceIndoor = 25 * np.random.rand(nLinks)
            distanceOutdoor = distancesInMeter2D - distanceIndoor
            indoorPathLoss = self.get_indoor_path_loss(distanceIndoor)

        C = self.get_c(nLinks, distanceOutdoor, UEantennaHeightm)
        environmentHeightm = self.get_environment_height(C, nLinks)

        # path loss LOS (NOTE: Vienna usa distancesInMeter2D, não distanceOutdoor)
        pathlossdB = self.get_los_pathloss(frequencyGHz, distancesInMeter2D, distancesInMeter3D,
                                           UEantennaHeightm, BSantennaHeightm, environmentHeightm)

        if not self.isLOS:
            nlosPathloss = self.get_nlos_pathloss(frequencyGHz, distancesInMeter3D, UEantennaHeightm,
                                                  BSantennaHeightm)
            pathlossdB = np.maximum(nlosPathloss, pathlossdB)

        # path loss total
        return pathlossdB + indoorPathLoss

    def get_nlos_pathloss(self, frequencyGHz, distancesInMeter3D, UEantennaHeightm, BSantennaHeightm):
        """Path loss NLOS — TR 36.873 V12.0.0 Tabela 7.2-1 (getNLOSpathloss)."""
        frequencyGHz = np.asarray(frequencyGHz, dtype=float)
        distancesInMeter3D = np.asarray(distancesInMeter3D, dtype=float)
        UEantennaHeightm = np.asarray(UEantennaHeightm, dtype=float)
        BSantennaHeightm = np.asarray(BSantennaHeightm, dtype=float)
        h = self.averageBuildingHeightm

        return (161.04 - 7.1 * np.log10(self.streetWidthm) + 7.5 * np.log10(h)
                - (24.37 - 3.7 * (h / BSantennaHeightm) ** 2) * np.log10(BSantennaHeightm)
                + (43.42 - 3.1 * np.log10(BSantennaHeightm)) * (np.log10(distancesInMeter3D) - 3)
                + 20 * np.log10(frequencyGHz)
                - (3.2 * (np.log10(17.625)) ** 2 - 4.97) - 0.6 * (UEantennaHeightm - 1.5))

    def get_environment_height(self, C, nLinks):
        """Altura efetiva do ambiente (getEnvironmentHeight, Hidden).

        NOTE(Vienna): aqui, ao contrário do UrbanMacro5G, os valores sorteados
        {12,15,18,21} são atribuídos onde isHOne==1 (semântica invertida em
        relação ao comentário/padrão). Além disso, no MATLAB isHOne é double
        (binornd) e é usado como índice — daria erro se houver zeros. Aqui o
        índice é convertido para lógico, mantendo a atribuição onde isHOne==1.
        """
        environmentHeight = np.ones(nLinks)

        isHOne = np.random.binomial(1, 1.0 / (1.0 + np.asarray(C, dtype=float))).astype(bool)
        nSamples = int(np.sum(isHOne))

        values = np.array([12, 15, 18, 21])
        nValues = values.shape[0]
        environmentHeight[isHOne] = values[np.random.randint(0, nValues, nSamples)]
        return environmentHeight

    @staticmethod
    def get_c(nLinks, outDistance, UEantennaHeightm):
        """C e g(d2D) — TR 36.873 V12.0.0 Tabela 7.2-2 (getC)."""
        outDistance = np.broadcast_to(np.asarray(outDistance, dtype=float), (nLinks,))
        UEantennaHeightm = np.broadcast_to(np.asarray(UEantennaHeightm, dtype=float), (nLinks,))
        g = np.zeros(nLinks)
        C = np.zeros(nLinks)
        isUEhigh = (UEantennaHeightm > 13) & (UEantennaHeightm < 23)
        iCalcG = outDistance > 18
        iCalcG = iCalcG & isUEhigh
        # NOTE: a notação de g no padrão é ambígua, mas 1.25e-6 está correto
        g[iCalcG] = 1.25e-6 * outDistance[iCalcG] ** 3 * np.exp(-outDistance[iCalcG] / 150)
        C[isUEhigh] = ((UEantennaHeightm[isUEhigh] - 13) / 10) ** 1.5 * g[isUEhigh]
        return C
