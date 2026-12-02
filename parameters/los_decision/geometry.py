"""Equivalente a parameters.losDecision.Geometry (Vienna 5G SL Simulator)."""
import numpy as np

from .los_decision_super import losDecisionSuper


class Geometry(losDecisionSuper):
    """Decisão LOS/NLOS baseada na geometria do cenário (mapa de bloqueios).

    initial author: Christoph Buchner
    """

    def get_los(self, nLinks, nUser, nAntenna, nSegment, blockageMap, distance=None, userHeight=None):
        """Define LOS a partir do blockageMap gerado pela geometria de bloqueios.

        output:
            isLos: [nUsers x nAntennas x nSegments]logical
        """
        if blockageMap is not None and np.size(blockageMap) > 0:
            blockageMap = np.asarray(blockageMap)
            # MATLAB descarta dimensões finais unitárias: garante 4 dimensões
            # [nAntennas x nUsers x nWalls x nSegment]
            while blockageMap.ndim < 4:
                blockageMap = blockageMap[..., np.newaxis]
            # tabela que indica quais enlaces atravessam um bloqueio
            # sum(blockageMap, 3) == 0 -> [nAntennas x nUsers x 1 x nSegment]
            isLos = np.sum(blockageMap, axis=2, keepdims=True) == 0
            # permute(isLos, [2,1,4,3]) -> [nUsers x nAntennas x nSegment x 1]
            isLos = np.transpose(isLos, (1, 0, 3, 2))[:, :, :, 0]
        else:
            isLos = np.ones((nUser, nAntenna, nSegment), dtype=bool)
        return isLos
