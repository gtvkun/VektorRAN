"""Equivalente a parameters.losDecision.UrbanMacro3D (Vienna 5G SL Simulator)."""
import numpy as np

from .los_decision_super import losDecisionSuper
# STUB: substituir por macroscopic_pathloss_model (UrbanMacro3D) quando portado
from parameters.pathloss_parameters._stubs import UrbanMacro3D as _UrbanMacro3DModel


class UrbanMacro3D(losDecisionSuper):
    """LOS segundo 3GPP TR 36.873 (V12.0.0) Tabela 7.2-2, pág. 22."""

    def get_los(self, nLinks, nUser, nAntenna, nSegment, blockageMap, outDistance, UEantennaHeightm):
        """Calcula LOS segundo 3GPP TR 36.873 (V12.0.0) Tabela 7.2-2.

        output:
            isLos: [nUsers x nAntennas x nSegments]logical
        """
        outDistance = self._as_link_vector(outDistance)
        UEantennaHeightm = self._as_link_vector(UEantennaHeightm)
        C = _UrbanMacro3DModel.get_c(nLinks, outDistance, UEantennaHeightm)
        PLos = (np.minimum(18.0 / outDistance, 1) * (1 - np.exp(-outDistance / 63))
                + np.exp(-outDistance / 63)) * (1 + C)
        isLos = np.random.rand(nLinks) <= PLos
        return self._reshape_links(isLos, nUser, nAntenna, nSegment)
