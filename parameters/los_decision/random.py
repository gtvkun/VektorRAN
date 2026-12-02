"""Equivalente a parameters.losDecision.Random (Vienna 5G SL Simulator)."""
import numpy as np

from .los_decision_super import losDecisionSuper


class Random(losDecisionSuper):
    """LOS/NLOS decidido aleatoriamente com uma probabilidade fixa.

    initial author: Christoph Buchner
    """

    def __init__(self):
        # probabilidade de um usuário ser LOS para todas as antenas em todos
        # os instantes, [1x1]double
        self.losProbability = 0.5

    def get_los(self, nLinks, nUser, nAntenna, nSegment, blockageMap=None, distance=None, userHeight=None):
        """Decisão LOS aleatória de acordo com losProbability.

        output:
            isLos: [nUsers x nAntennas x nSegments]logical
        """
        # rand(nUser, nAntenna, nSegment) <= losProbability
        return np.random.rand(nUser, nAntenna, nSegment) <= self.losProbability
