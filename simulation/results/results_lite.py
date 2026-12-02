"""Equivalente a simulation.results.ResultsLite (Vienna 5G SL Simulator)."""
from __future__ import annotations

from typing import Any

from .results_superclass import ResultsSuperclass


class ResultsLite(ResultsSuperclass):
    """Resultados lite: SNR e SINR preliminares (opcionalmente elementos de rede)."""

    def show_all_plots(self) -> None:
        # se os resultados de rede foram salvos, plota a cena inicial
        if self._is_network_saved():
            self.networkResults.plot_all_network_elements(0)

        self.plot_user_lite_sinr_ecdf()
        self.plot_user_wideband_sinr()

    @staticmethod
    def estimate_result_size(params: Any) -> float:
        """Tamanho estimado (bytes) do resultado lite (sem networkResults)."""
        return ResultsLite.estimate_snr_result_size(params)
