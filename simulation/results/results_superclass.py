"""Equivalente a simulation.results.ResultsSuperclass (Vienna 5G SL Simulator)."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Optional

import numpy as np

from .._stubs import my_ecdf
from .._utils import Struct, isempty


class ResultsSuperclass(ABC):
    """Superclasse abstrata de todos os resultados.

    Guarda os resultados obtidos em qualquer tipo de simulação (SNR e SINR
    preliminares) e fornece funções de plot. A montagem é feita pelos
    postprocessors em simulation.postprocessing.
    """

    def __init__(self) -> None:
        # parameters.Parameters (0 se não setado)
        self.params: Any = 0
        # resultados de rede (simulation.results.ResultsNetwork) opcionais
        self.networkResults: Any = "no network results saved"
        # [nSlotsTotal] bool indicador de novo segmento
        self.isNewSegment: Optional[np.ndarray] = None
        # [nUser x nSlotsTotal] SNR/SINR lite em dB
        self.liteSnrDLdB: Optional[np.ndarray] = None
        self.liteSnrULdB: Optional[np.ndarray] = None
        self.liteSinrDLdB: Optional[np.ndarray] = None
        self.liteSinrULdB: Optional[np.ndarray] = None
        # [nUsers x nSegmentsTotal] SINR wideband em dB
        self.widebandSinrdB: Optional[np.ndarray] = None
        # [nUsers x nSegmentsTotal] índice (0-based) da BS associada
        self.userToBSassignment: Optional[np.ndarray] = None
        # tempo de simulação em s
        self.simulationTime: float = float("nan")
        # resultados adicionais (ver parameters.SaveObject)
        self.additional: Struct = Struct()

    # ------------------------------------------------------------------
    # métodos abstratos
    # ------------------------------------------------------------------
    @abstractmethod
    def show_all_plots(self) -> None:
        """Mostra todos os plots que podem ser produzidos."""

    @staticmethod
    @abstractmethod
    def estimate_result_size(params: Any) -> float:
        """Estima quantos bytes serão necessários para salvar os resultados."""

    # ------------------------------------------------------------------
    # protegidos
    # ------------------------------------------------------------------
    def _is_network_saved(self) -> bool:
        from .results_network import ResultsNetwork
        return isinstance(self.networkResults, ResultsNetwork)

    def _get_users(self) -> int:
        """Número de usuários a partir dos parâmetros."""
        n_users = 0
        for upa in self.params.userParameters.values():
            n_users += len(upa.indices)
        return n_users

    # ------------------------------------------------------------------
    # plots
    # ------------------------------------------------------------------
    def plot_user_lite_sinr_ecdf(self) -> None:
        """ECDF do SINR/SNR lite dos usuários."""
        import matplotlib.pyplot as plt

        plt.figure()
        leg = []
        if not isempty(self.liteSnrDLdB):
            my_ecdf(np.asarray(self.liteSinrDLdB).ravel(order="F"))
            my_ecdf(np.asarray(self.liteSnrDLdB).ravel(order="F"))
            leg += ["DL SINR", "DL SNR"]
        if not isempty(self.liteSnrULdB):
            my_ecdf(np.asarray(self.liteSinrULdB).ravel(order="F"))
            my_ecdf(np.asarray(self.liteSnrULdB).ravel(order="F"))
            leg += ["UL SINR", "UL SNR"]

        plt.xlabel("lite SINR in dB")
        plt.ylabel("ECDF")
        plt.title("User Lite SINR")
        plt.legend(leg, loc="upper left")

    def plot_user_wideband_sinr(self) -> None:
        """ECDF do SINR wideband dos usuários."""
        import matplotlib.pyplot as plt

        plt.figure()
        if not isempty(self.widebandSinrdB):
            my_ecdf(np.asarray(self.widebandSinrdB).ravel(order="F"))
        plt.xlabel("wideband SINR in dB")
        plt.ylabel("ECDF")
        plt.title("User Wideband SINR")

    def plot_scene(self, time: int, i: Optional[int] = None) -> None:
        """Plota o cenário no slot ``time`` (0-based) na figura ``i``."""
        if not self._is_network_saved():
            raise RuntimeError("Network elements not saved in this result. Plot not available.")
        if i is not None:
            self.networkResults.plot_all_network_elements(time, i)
        else:
            self.networkResults.plot_all_network_elements(time)

    # ------------------------------------------------------------------
    # estáticos
    # ------------------------------------------------------------------
    @staticmethod
    def estimate_snr_result_size(params: Any) -> float:
        """Estimativa de memória (bytes) para os resultados de SNR e SINR."""
        mem = 0
        n_users = 0
        for upa in params.userParameters.values():
            n_users += upa.get_estimated_user_count(params)

        # pior caso de número de segmentos
        n_segments_total = params.time.nSlotsTotal

        mem += n_users * n_segments_total
        # tamanho de um double
        return mem * 8
