"""Dependências não portadas usadas por link_quality_model.

Reexporta os stubs de ``tools`` definidos em ``network_elements._stubs``
(mesmo porte). STUB: portar tools.HiddenHandle, tools.todB, tools.dBto.
"""
from network_elements._stubs import HiddenHandle, todB, dBto, get_dl_transmission_parameters  # noqa: F401
