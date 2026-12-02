"""Equivalente ao pacote simulation.postprocessing (Vienna 5G SL Simulator).

Postprocessors extraem os resultados de cada chunk e os combinam:
    PostprocessorSuperclass - classe base (extratores estáticos)
    FullPP                  - resultados completos (ResultsFull)
    LiteNoNetworkPP         - lite, sem rede (ResultsLite)
    LiteWithNetworkPP       - lite, com rede (ResultsLite + ResultsNetwork)
"""
from .postprocessor_superclass import PostprocessorSuperclass
from .full_pp import FullPP
from .lite_no_network_pp import LiteNoNetworkPP
from .lite_with_network_pp import LiteWithNetworkPP

__all__ = ["PostprocessorSuperclass", "FullPP", "LiteNoNetworkPP", "LiteWithNetworkPP"]
