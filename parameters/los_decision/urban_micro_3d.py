"""Equivalente a parameters.losDecision.UrbanMicro3D (Vienna 5G SL Simulator)."""
import numpy as np

from .los_decision_super import losDecisionSuper


class UrbanMicro3D(losDecisionSuper):
    """LOS segundo 3GPP TR 36.873 (V12.0.0) Tabela 7.2-2, pág. 22."""

    def get_los(self, nLinks, nUser, nAntenna, nSegment, blockageMap, distance, userHeight=None):
        """Calcula LOS segundo 3GPP TR 36.873 (V12.0.0) Tabela 7.2-2.

        output:
            isLos: [nUsers x nAntennas x nSegments]logical
        """
        distance = self._as_link_vector(distance)
        PLos = np.minimum(18.0 / distance, 1) * (1 - np.exp(-distance / 36)) + np.exp(-distance / 36)
        isLos = PLos >= np.random.rand(nLinks)
        return self._reshape_links(isLos, nUser, nAntenna, nSegment)
