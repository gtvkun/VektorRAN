"""Equivalente a macroscopicPathlossModel.StreetCanyon (Vienna 5G SL Simulator)."""
import numpy as np

from .pathloss_model import PathlossModel


class StreetCanyon(PathlossModel):
    """UMi Street Canyon LOS — 3GPP TR 38.901.

    Aplicabilidade: f 0.5-100 GHz, hUT 1.5-22.5 m, hBS 10 m, d2D 10-5000 m.
    """

    def get_pathloss(self, frequencyGHz, distancesInMeter2D, distancesInMeter3D, UEantennaHeightm, BSantennaHeightm,
                     *args):
        frequencyGHz, distancesInMeter2D, distancesInMeter3D, UEantennaHeightm, BSantennaHeightm = (
            np.array(a, dtype=float) for a in np.broadcast_arrays(
                frequencyGHz, distancesInMeter2D, distancesInMeter3D, UEantennaHeightm, BSantennaHeightm))

        # Nota 1 Tabela 7.4.1-1 do 3GPP TR 38.901
        environmentHeight = 1
        dBp = PathlossModel.get_distance_break_point(frequencyGHz, UEantennaHeightm, BSantennaHeightm,
                                                     environmentHeight)
        # indBp ... distância 2D maior que o breakpoint
        indBp = distancesInMeter2D > dBp

        # PL1 (antes do breakpoint)
        pathlossdB = 32.4 + 21 * np.log10(distancesInMeter3D) + 20 * np.log10(frequencyGHz)

        # PL2 (adicional após o breakpoint)
        pathlossdB[indBp] = (pathlossdB[indBp]
                             + 19 * np.log10(distancesInMeter3D[indBp])
                             - 9.5 * np.log10(dBp[indBp] ** 2
                                              + (BSantennaHeightm[indBp] - UEantennaHeightm[indBp]) ** 2))
        return pathlossdB
