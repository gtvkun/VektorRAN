"""Equivalente a parameters.losDecision.RuralMacro5G (Vienna 5G SL Simulator)."""
import numpy as np

from .los_decision_super import losDecisionSuper


class RuralMacro5G(losDecisionSuper):
    """Probabilidade LOS de 3GPP TR 38.901 Tabela 7.4.2-1 (RMa)."""

    def get_los(self, nLinks, nUser, nAntenna, nSegment, blockageMap, distancesInMeter2D, userHeight=None):
        """Aplica a probabilidade LOS de 3GPP TR 38.901 Tabela 7.4.2-1.

        output:
            isLos: [nUsers x nAntennas x nSegments]logical
        """
        distancesInMeter2D = self._as_link_vector(distancesInMeter2D)
        LOS_prob = np.minimum(np.exp(-(distancesInMeter2D - 10) / 1000), 1)
        isLos = LOS_prob >= np.random.rand(nLinks)
        return self._reshape_links(isLos, nUser, nAntenna, nSegment)
