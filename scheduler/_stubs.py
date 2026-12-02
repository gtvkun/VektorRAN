"""Stubs para dependências do pacote scheduler ainda não portadas.

Cada classe tenta primeiro importar a versão real (quando o outro pacote já
estiver portado); se não existir, usa o stub mínimo abaixo.
"""
from __future__ import annotations

import numpy as np

STUB_MODE_BS = False

try:  # networkElements.bs.BaseStation
    from network_elements.bs.base_station import BaseStation  # type: ignore
except ImportError:  # pragma: no cover
    STUB_MODE_BS = True

    class BaseStation:
        """STUB: portar networkElements.bs.BaseStation"""

try:  # networkElements.bs.CompositeBasestation
    from network_elements.bs.composite_basestation import CompositeBasestation  # type: ignore
except ImportError:  # pragma: no cover
    STUB_MODE_BS = True

    class CompositeBasestation(BaseStation):
        """STUB: portar networkElements.bs.CompositeBasestation"""


try:  # networkElements.NetworkElementWithPosition
    from network_elements.network_element_with_position import NetworkElementWithPosition  # type: ignore
except ImportError:  # pragma: no cover

    class NetworkElementWithPosition:
        """STUB: portar networkElements.NetworkElementWithPosition

        Só o método estático usado pelo scheduler (getNoisePowerW) está
        implementado, de forma idêntica ao Vienna.
        """

        @staticmethod
        def get_noise_power_w(network_element_list, resource_grid):
            thermal = np.array([e.thermalNoisedB for e in network_element_list], dtype=float)
            return 10.0 ** (thermal / 10.0) * resource_grid.nRBFreq


def is_composite_basestation(bs) -> bool:
    """isa(bs, 'networkElements.bs.CompositeBasestation') (com fallback duck-typing em modo stub)."""
    if isinstance(bs, CompositeBasestation):
        return True
    return STUB_MODE_BS and hasattr(bs, 'subBaseStationList')


def is_basestation(bs) -> bool:
    """isa(bs, 'networkElements.bs.BaseStation') (com fallback duck-typing em modo stub)."""
    if isinstance(bs, BaseStation):
        return True
    return STUB_MODE_BS and hasattr(bs, 'antennaList')
