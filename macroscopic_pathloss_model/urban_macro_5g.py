"""Equivalente a macroscopicPathlossModel.UrbanMacro5G (Vienna 5G SL Simulator)."""
import numpy as np

from .pathloss_model import PathlossModel


class UrbanMacro5G(PathlossModel):
    """Cenário UMa — 3GPP TR 38.901.

    Faixas: f 0.5-100 GHz, hUT 1.5-22.5 m, hBS 10-150 m, d2D 10-5000 m.
    """

    def __init__(self, isLOS):
        # [1x1]logical modelo usado em cenário LOS
        self.isLOS = isLOS

    def get_pathloss(self, frequencyGHz, distancesInMeter2D, distancesInMeter3D, UEantennaHeightm, BSantennaHeightm,
                     *args):
        distancesInMeter2D = np.atleast_1d(np.asarray(distancesInMeter2D, dtype=float))
        nLinks = distancesInMeter2D.shape[-1]
        C = self.get_c(distancesInMeter2D, UEantennaHeightm, nLinks)
        evironmentHeightm = self.get_environment_height(C, nLinks)

        # path loss LOS
        pathlossdB = self.get_los_pathloss(frequencyGHz, distancesInMeter2D, distancesInMeter3D,
                                           UEantennaHeightm, BSantennaHeightm, evironmentHeightm)

        if not self.isLOS:
            # path loss NLOS
            # NOTE(Vienna): passa BSantennaHeightm no lugar de UEantennaHeightm
            # (bug do original, mantido por fidelidade).
            nlosPathloss = self.get_nlos_pathloss(frequencyGHz, distancesInMeter3D, BSantennaHeightm)
            pathlossdB = np.maximum(nlosPathloss, pathlossdB)
        return pathlossdB

    def get_nlos_pathloss(self, frequencyGHz, distancesInMeter3D, UEantennaHeightm):
        """Path loss NLOS (getNLOSpathloss)."""
        return (13.54 + 39.08 * np.log10(np.asarray(distancesInMeter3D, dtype=float))
                + 20 * np.log10(np.asarray(frequencyGHz, dtype=float))
                - 0.6 * (np.asarray(UEantennaHeightm, dtype=float) - 1.5))

    def get_nlos_pathloss_optional(self, frequencyGHz, distancesInMeter3D):
        """Path loss NLOS opcional (transição LOS/NLOS). NOTE: nunca usado no Vienna."""
        return (32.4
                + 20 * np.log10(np.asarray(frequencyGHz, dtype=float))
                + 30 * np.log10(np.asarray(distancesInMeter3D, dtype=float)))

    def get_los_pathloss(self, frequencyGHz, distancesInMeter2D, distancesInMeter3D, UEantennaHeightm,
                         BSantennaHeightm, environmentHeight):
        """Path loss LOS (getLOSpathloss)."""
        frequencyGHz, distancesInMeter2D, distancesInMeter3D, UEantennaHeightm, BSantennaHeightm, environmentHeight = (
            np.array(a, dtype=float) for a in np.broadcast_arrays(
                frequencyGHz, distancesInMeter2D, distancesInMeter3D, UEantennaHeightm, BSantennaHeightm,
                environmentHeight))

        # dBp ... breakpoint
        dBp = PathlossModel.get_distance_break_point(frequencyGHz, UEantennaHeightm, BSantennaHeightm,
                                                     environmentHeight)
        indBp = distancesInMeter2D > dBp

        # PL1
        pathlossdB = 28 + 22 * np.log10(distancesInMeter3D) + 20 * np.log10(frequencyGHz)

        # PL2 adicional
        pathlossdB[indBp] = (pathlossdB[indBp]
                             + 18 * np.log10(distancesInMeter3D[indBp])
                             - 9 * np.log10(dBp[indBp] ** 2
                                            + (BSantennaHeightm[indBp] - UEantennaHeightm[indBp]) ** 2))
        return pathlossdB

    def get_environment_height(self, C, nLinks):
        """Altura efetiva do ambiente (getEnvironmentHeight, Hidden).

        Igual a 1 m com probabilidade 1/(1+C); caso contrário sorteada
        uniformemente de {12, 15, 18, 21} (TR 36.873 tabela 7.2-2).
        """
        evironmentHeight = np.ones(nLinks)
        isHOne = np.random.binomial(1, 1.0 / (1.0 + np.asarray(C, dtype=float))).astype(bool)
        nSamples = int(np.sum(~isHOne))

        values = np.array([12, 15, 18, 21])
        nValues = values.shape[0]
        evironmentHeight[~isHOne] = values[np.random.randint(0, nValues, nSamples)]
        return evironmentHeight

    @staticmethod
    def get_c(outDistance, UEantennaHeightm, nLinks):
        """C para probabilidade do ambiente (getC) — TR 36.873 tabela 7.2-2.

        NOTE(Vienna): diferente do UrbanMacro3D, aqui o fator g(d2D) não é
        aplicado (mantido por fidelidade).
        """
        outDistance = np.asarray(outDistance, dtype=float)
        UEantennaHeightm = np.broadcast_to(np.asarray(UEantennaHeightm, dtype=float), (nLinks,))
        C = np.zeros(nLinks)

        isUEhigh = (UEantennaHeightm > 13) & (UEantennaHeightm < 23)

        iCalcG = outDistance > 18
        iCalcG = iCalcG & isUEhigh

        C[iCalcG] = ((UEantennaHeightm[iCalcG] - 13) / 10) ** 1.5
        return C
