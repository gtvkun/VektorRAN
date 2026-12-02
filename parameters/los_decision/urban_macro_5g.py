"""Equivalente a parameters.losDecision.UrbanMacro5G (Vienna 5G SL Simulator)."""
import numpy as np

from .los_decision_super import losDecisionSuper
# STUB: substituir por macroscopic_pathloss_model (UrbanMacro5G) quando portado
from parameters.pathloss_parameters._stubs import UrbanMacro5G as _UrbanMacro5GModel


class UrbanMacro5G(losDecisionSuper):
    """LOS segundo 3GPP TR 38.901 (V 14.0.0) Release 14, pág. 28, Tabela 7.4.2-1."""

    def get_los(self, nLinks, nUser, nAntenna, nSegment, blockageMap, outDistance, UEantennaHeightm):
        """Calcula LOS segundo 3GPP TR 38.901 Tabela 7.4.2-1 (UMa).

        output:
            isLos: [nUsers x nAntennas x nSegments]logical
        """
        outDistance = self._as_link_vector(outDistance)
        UEantennaHeightm = self._as_link_vector(UEantennaHeightm)
        C = _UrbanMacro5GModel.get_c(outDistance, UEantennaHeightm, nLinks)
        PLos = np.minimum(
            (18.0 / outDistance + np.exp(-outDistance / 63) * (1 - 18.0 / outDistance))
            * (1 + 5 / 4 * C * (outDistance / 100) ** 3 * np.exp(-outDistance / 150)),
            1)
        isLos = np.random.rand(nLinks) <= PLos
        return self._reshape_links(isLos, nUser, nAntenna, nSegment)
