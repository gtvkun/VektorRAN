"""Equivalente a macroscopicPathlossModel.Super3D (Vienna 5G SL Simulator)."""
from abc import abstractmethod

import numpy as np

from .pathloss_model import PathlossModel


class Super3D(PathlossModel):
    """Path loss 3GPP TR 36.873 V12.0.0 (UMa/UMi, LOS, NLOS, O2I), 2-6 GHz."""

    def __init__(self, isLOS, isIndoor):
        # [1x1]logical modelo usado para links LOS
        self.isLOS = isLOS
        # [1x1]logical modelo usado para links indoor
        self.isIndoor = isIndoor

    @abstractmethod
    def get_nlos_pathloss(self, *args):
        """Path loss NLOS para todos os links (getNLOSpathloss)."""

    def get_indoor_path_loss(self, distanceIndoor):
        """Path loss indoor para todos os links (getIndoorPathLoss)."""
        return 0.5 * np.asarray(distanceIndoor, dtype=float)

    def get_los_pathloss(self, frequencyGHz, distancesInMeter2D, distancesInMeter3D,
                         UEantennaHeightm, BSantennaHeightm, evironmentHeightm):
        """Path loss LOS (getLOSpathloss)."""
        frequencyGHz, distancesInMeter2D, distancesInMeter3D, UEantennaHeightm, BSantennaHeightm, evironmentHeightm = (
            np.array(a, dtype=float) for a in np.broadcast_arrays(
                frequencyGHz, distancesInMeter2D, distancesInMeter3D, UEantennaHeightm, BSantennaHeightm,
                evironmentHeightm))

        # NOTE: no Vienna `nLinks = size(distancesInMeter2D,1)` (=1) e o array
        # cresce via indexação lógica; aqui alocado já com o tamanho final.
        losPathloss = np.zeros(distancesInMeter2D.shape)
        # NOTE(Vienna): argumentos passados fora de ordem para
        # getdistanceBreakPoint (BS, UE, f, hE em vez de f, UE, BS, hE);
        # mantido por fidelidade -> dBp = 4*(f-hE)*(hUE-hE)*hBS*1e9/c.
        distancesBreakPoint = PathlossModel.get_distance_break_point(
            BSantennaHeightm, UEantennaHeightm, frequencyGHz, evironmentHeightm)

        belowBreakpoint = distancesInMeter2D < distancesBreakPoint
        aboveBreakpoint = distancesInMeter2D >= distancesBreakPoint

        # abaixo do breakpoint
        losPathloss[belowBreakpoint] = (22.0 * np.log10(distancesInMeter3D[belowBreakpoint]) + 28.0
                                        + 20 * np.log10(frequencyGHz[belowBreakpoint]))
        # acima do breakpoint
        losPathloss[aboveBreakpoint] = (40 * np.log10(distancesInMeter3D[aboveBreakpoint]) + 28
                                        + 20 * np.log10(frequencyGHz[aboveBreakpoint])
                                        - 9 * np.log10(distancesBreakPoint[aboveBreakpoint] ** 2
                                                       + (BSantennaHeightm[aboveBreakpoint]
                                                          - UEantennaHeightm[aboveBreakpoint]) ** 2))
        return losPathloss

    def _set_rand_ue_antenna_heigthm_3d(self):
        """Define a altura da antena do UE conforme o padrão (setRandUEantennaHeigthm3D, protected).

        NOTE: código morto no Vienna — usa propriedades inexistentes
        (nLinks, outdoor2indoor, UEantennaHeightm) e `randi(maxNumFloor)` com
        vetor. Portado com a semântica aparente: andar uniforme em
        [1, maxNumFloor] por link outdoor2indoor, maxNumFloor uniforme em [4, 8].
        """
        outdoor2indoor = np.asarray(self.outdoor2indoor, dtype=bool)
        floorNo = np.ones(self.nLinks)
        maxNumFloor = np.random.randint(1, 6, int(np.sum(outdoor2indoor))) + 3
        floorNo[outdoor2indoor] = np.random.randint(1, maxNumFloor + 1)
        self.UEantennaHeightm = 3 * (floorNo - 1) + 1.5
