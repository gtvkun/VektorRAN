"""Equivalente a macroscopicPathlossModel.UrbanMicro3D (Vienna 5G SL Simulator)."""
import numpy as np

from .super_3d import Super3D


class UrbanMicro3D(Super3D):
    """UMi 3D — 3GPP TR 36.873 V12.0.0 (2-6 GHz)."""

    def __init__(self, isLOS, isIndoor):
        super().__init__(isLOS, isIndoor)

    def get_pathloss(self, frequencyGHz, distancesInMeter2D, distancesInMeter3D, UEantennaHeightm, BSantennaHeightm,
                     *args):
        distancesInMeter2D = np.atleast_1d(np.asarray(distancesInMeter2D, dtype=float))
        nLinks = distancesInMeter2D.shape[-1]

        if self.isIndoor:
            distanceIndoor = 25 * np.random.rand(nLinks)
            indoorPathLoss = self.get_indoor_path_loss(distanceIndoor)
        else:
            distanceIndoor = np.zeros(nLinks)
            indoorPathLoss = np.zeros(nLinks)

        distanceOutdoor = distancesInMeter2D - distanceIndoor
        evironmentHeightm = np.ones(nLinks)

        # path loss LOS
        pathlossdB = self.get_los_pathloss(frequencyGHz, distanceOutdoor, distancesInMeter3D,
                                           UEantennaHeightm, BSantennaHeightm, evironmentHeightm)

        if not self.isLOS:
            # NOTE(Vienna): chamada com (f, d3D, hUE) para assinatura
            # (d3D, f, hUE) — frequência e distância trocadas. Mantido por fidelidade.
            nlosPathloss = self.get_nlos_pathloss(frequencyGHz, distancesInMeter3D, UEantennaHeightm)
            pathlossdB = np.maximum(nlosPathloss, pathlossdB)

        return pathlossdB + indoorPathLoss

    def get_nlos_pathloss(self, distancesInMeter3D, frequencyGHz, UEantennaHeightm):
        """Path loss NLOS — TR 36.873 V12.0.0 Tabela 7.2-1 (getNLOSpathloss)."""
        return (36.7 * np.log10(np.asarray(distancesInMeter3D, dtype=float)) + 22.7
                + 26 * np.log10(np.asarray(frequencyGHz, dtype=float))
                - 0.3 * (np.asarray(UEantennaHeightm, dtype=float) - 1.5))
