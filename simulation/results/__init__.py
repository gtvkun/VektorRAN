"""Equivalente ao pacote simulation.results (Vienna 5G SL Simulator).

Classes de resultado montadas pelos postprocessors:
    ResultsSuperclass - superclasse abstrata
    ResultsLite       - resultados lite (SNR/SINR preliminares)
    ResultsFull       - resultados completos
    ResultsNetwork    - elementos de rede salvos
    ResultsCombined   - combinação de vários resultados para plot
    TemporaryResult   - resultado temporário de um slot
"""
from .results_superclass import ResultsSuperclass
from .results_lite import ResultsLite
from .results_full import ResultsFull
from .results_network import ResultsNetwork
from .results_combined import ResultsCombined
from .temporary_result import TemporaryResult

__all__ = [
    "ResultsSuperclass",
    "ResultsLite",
    "ResultsFull",
    "ResultsNetwork",
    "ResultsCombined",
    "TemporaryResult",
]
