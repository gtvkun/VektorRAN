"""Equivalente a simulation.results.ResultsCombined (Vienna 5G SL Simulator)."""
from __future__ import annotations

import warnings
from typing import Any

import numpy as np

from .._stubs import my_ecdf
from .._utils import isempty
from .results_full import ResultsFull


class ResultsCombined:
    """Combina dois ou mais resultados de simulação para plotá-los juntos.

    Exemplo:
        res = ResultsCombined(result1, result2)
        res.show_all_plots()
    """

    def __init__(self, result1: Any, result2: Any) -> None:
        self.results: list = [result1]
        self.isFullResult: bool = isinstance(result1, ResultsFull)
        self.add_result(result2)

    def add_result(self, result: Any) -> None:
        """Adiciona outro resultado à combinação."""
        if type(self.results[0]) is not type(result):
            raise TypeError("Only results of the same type can be combined")
        self.results.append(result)

    def show_all_plots(self) -> None:
        self.plot_user_lite_sinr_ecdf()
        self.plot_user_wideband_sinr()
        if self.isFullResult:
            self.plot_user_bler()
            self.plot_user_throughput_ecdf()
            self.plot_user_effective_sinr_ecdf()

    def plot_user_sinr_ecdf(self) -> None:
        """ECDF do SINR/SNR lite DL combinado (total de segmentos deve ser igual)."""
        import matplotlib.pyplot as plt

        plt.figure()
        lite_sinr = np.vstack([r.liteSinrDLdB for r in self.results])
        lite_snr = np.vstack([r.liteSnrDLdB for r in self.results])
        my_ecdf(lite_sinr.ravel(order="F"))
        my_ecdf(lite_snr.ravel(order="F"))
        plt.xlabel("Lite SINR (dB)")
        plt.ylabel("ECDF")
        plt.title("User SINR")
        plt.legend(["SINR", "SNR"], loc="lower right")

    # NOTE: o Vienna chama plotUserLiteSinrEcdf/plotUserWidebandSinr em
    # showAllPlots mas não os define em ResultsCombined (erro em runtime).
    # Aqui são implementados de forma equivalente aos de ResultsSuperclass.
    def plot_user_lite_sinr_ecdf(self) -> None:
        self.plot_user_sinr_ecdf()

    def plot_user_wideband_sinr(self) -> None:
        import matplotlib.pyplot as plt

        plt.figure()
        values = [np.asarray(r.widebandSinrdB).ravel(order="F")
                  for r in self.results if not isempty(r.widebandSinrdB)]
        if values:
            my_ecdf(np.concatenate(values))
        plt.xlabel("wideband SINR in dB")
        plt.ylabel("ECDF")
        plt.title("User Wideband SINR")

    def plot_user_bler(self) -> None:
        """BLER médio por usuário de todos os resultados."""
        import matplotlib.pyplot as plt

        if not self.isFullResult:
            raise RuntimeError("Can not plot for lite result.")

        # NOTE: o Vienna sobrescreve o acumulador a cada resultado (bug);
        # aqui as médias de todos os resultados são concatenadas.
        all_means = []
        for result in self.results:
            bler_values = np.array(result.BLER.DL, dtype=float)
            rows_of_unscheduled = np.all(bler_values == 0, axis=1)
            bler_values[bler_values == 0] = np.nan
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                user_mean_bler = np.nanmean(bler_values, axis=1)
            user_mean_bler[rows_of_unscheduled] = 0
            all_means.append(user_mean_bler)

        user_mean_bler = np.concatenate(all_means) if all_means else np.array([])
        user_mean_bler = user_mean_bler[~np.isnan(user_mean_bler)]

        plt.figure()
        plt.stem(np.arange(1, user_mean_bler.size + 1), user_mean_bler)
        plt.xlabel("User Nr")
        plt.ylabel("Average BLER")
        plt.title("User BLER")

    def plot_user_throughput_ecdf(self) -> None:
        """ECDF do throughput (Mbit/s) de todos os resultados."""
        import matplotlib.pyplot as plt

        if not self.isFullResult:
            raise RuntimeError("Can not plot for lite result.")

        plt.figure()
        dl_values, best_values = [], []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            for result in self.results:
                thr = result.userThroughputMBitPerSec
                dl_values.append(np.nanmean(thr.DL, axis=1))
                best_values.append(np.nanmean(thr.DLBestCQI, axis=1))

        my_ecdf(np.concatenate(dl_values))
        my_ecdf(np.concatenate(best_values))
        plt.xlabel("Throughput (Mbit/s)")
        plt.ylabel("ECDF")
        plt.title("User throughput")
        plt.legend(["DLFeedback", "DLbestCQI"], loc="lower right")

    def plot_user_effective_sinr_ecdf(self) -> None:
        """ECDF do SINR efetivo combinado."""
        import matplotlib.pyplot as plt

        if not self.isFullResult:
            raise RuntimeError("Can not plot for lite result.")

        plt.figure()
        parts = []
        for result in self.results:
            eff = np.asarray(result.effectiveSinr.DL, dtype=float)
            if eff.ndim == 2:
                eff = eff[:, :, None]
            parts.append(eff)
        combined = np.concatenate(parts, axis=0)

        non_nan_dl = np.sum(np.sum(~np.isnan(combined), axis=2), axis=1)
        non_nan_dl[non_nan_dl != 0] = 1
        reduced = combined[np.mod(non_nan_dl, 2).astype(bool), :, :]

        codeword_list_dl = []
        for i in range(combined.shape[1]):
            if not np.all(np.isnan(reduced[:, i, :])):
                my_ecdf(reduced[:, i, :].ravel(order="F"))
                codeword_list_dl.append(f"DL codeword{i + 1}")

        plt.xlabel("SINR (dB)")
        plt.ylabel("ECDF")
        plt.title("Effective user SINR")
        plt.legend(codeword_list_dl, loc="lower right")

    def plot_user_latency_ecdf(self) -> None:
        """ECDF da latência de pacotes de todos os usuários de todos os resultados."""
        import matplotlib.pyplot as plt

        if not self.isFullResult:
            raise RuntimeError("Can not plot for lite result.")

        values = []
        for result in self.results:
            cells = np.asarray(result.transmissionLatency, dtype=object).ravel(order="F")
            values += [np.asarray(c, dtype=float).ravel() for c in cells if not isempty(c)]
        latency = np.concatenate(values) if values else np.array([])

        if latency.size == 0 or np.all(np.isinf(latency)):
            warnings.warn(
                "Transmission latency plot will not be shown since insufficient number of packets "
                "has been transmitted, you may need to increase the simulation time or change the "
                "traffic model parameters.")
            return

        plt.figure()
        my_ecdf(latency)
        plt.xlabel("Latency(ms)")
        plt.ylabel("ECDF")
        plt.title("Packets latency")
