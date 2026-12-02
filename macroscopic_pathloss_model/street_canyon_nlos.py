"""Equivalente a macroscopicPathlossModel.StreetCanyonNLOS (Vienna 5G SL Simulator)."""
import numpy as np

from .street_canyon import StreetCanyon


class StreetCanyonNLOS(StreetCanyon):
    """UMi Street Canyon NLOS — 3GPP TR 38.901.

    Aplicabilidade: f 0.5-100 GHz, hUT 1.5-22.5 m, hBS 10 m, d2D 10-5000 m.
    """

    def get_pathloss(self, frequencyGHz, distancesInMeter2D, distancesInMeter3D, UEantennaHeightm, BSantennaHeightm,
                     *args):
        # path loss LOS
        losPathlossdB = super().get_pathloss(frequencyGHz, distancesInMeter2D, distancesInMeter3D,
                                             UEantennaHeightm, BSantennaHeightm)

        # path loss NLOS
        nlosPathloss = (22.4 + 35.3 * np.log10(np.asarray(distancesInMeter3D, dtype=float))
                        + 21.3 * np.log10(np.asarray(frequencyGHz, dtype=float))
                        - 0.3 * (np.asarray(UEantennaHeightm, dtype=float) - 1.5))
        return np.maximum(nlosPathloss, losPathlossdB)

    @staticmethod
    def get_nlos_pathloss_optional(frequencyGHz, distancesInMeter3D):
        """Path loss NLOS opcional (transição LOS/NLOS). NOTE: nunca usado no Vienna."""
        return (32.4 + 20 * np.log10(np.asarray(frequencyGHz, dtype=float))
                + 31.9 * np.log10(np.asarray(distancesInMeter3D, dtype=float)))
