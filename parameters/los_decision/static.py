"""Equivalente a parameters.losDecision.Static (Vienna 5G SL Simulator)."""
import numpy as np

from .los_decision_super import losDecisionSuper


class Static(losDecisionSuper):
    """Decisão LOS/NLOS constante para todos os usuários do grupo.

    initial author: Christoph Buchner

    see also parameters.setting.LOS
    """

    def __init__(self):
        # indicador de usuários LOS: True se LOS, False se NLOS
        # [1x1]logical
        self.isLos = False

    def get_los(self, nLinks, nUser, nAntenna, nSegment, blockageMap=None, distance=None, userHeight=None):
        """Decisão LOS/NLOS estática.

        output:
            isLos: [nUsers x nAntennas x nSegments]logical
        """
        # repmat(obj.isLos, nUser, nAntenna, nSegment)
        return np.full((nUser, nAntenna, nSegment), bool(self.isLos), dtype=bool)
