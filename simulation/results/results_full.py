"""Equivalente a simulation.results.ResultsFull (Vienna 5G SL Simulator)."""
from __future__ import annotations

import warnings
from typing import Any

import numpy as np

from parameters.setting.traffic_model_type import TrafficModelType

from .._stubs import my_ecdf
from .._utils import Struct, isempty
from .results_superclass import ResultsSuperclass


class ResultsFull(ResultsSuperclass):
    """Resultados completos: gerais + adicionais definidos em parameters.save."""

    def __init__(self) -> None:
        super().__init__()
        # Struct: DL/DLBestCQI [nActiveUserROI x nSlotsValidTotal] throughput em bit
        self.userThroughputBit: Any = None
        # Struct: DL [nUser x nCodeword x nSlotsTotal] SINR efetivo
        self.effectiveSinr: Any = None
        # Struct: DL [nUser x nSlotsTotal] BLER
        self.BLER: Any = None
        # [nUser x nChunk] array de objetos com listas de latências
        self.transmissionLatency: Any = None

    @property
    def userThroughputMBitPerSec(self) -> Struct:
        """Throughput dos usuários em Mbit/s (descarta usuários fora da ROI/inativos)."""
        slot_duration = self.params.time.slotDuration
        result = Struct(
            DL=np.asarray(self.userThroughputBit.DL) / 1e6 / slot_duration,
            DLBestCQI=np.asarray(self.userThroughputBit.DLBestCQI) / 1e6 / slot_duration,
        )

        # considera só a latência dos usuários na ROI
        latency = np.asarray(self.transmissionLatency, dtype=object)
        if latency.ndim == 1:
            latency = latency.reshape(-1, 1)
        user_list = self.networkResults.userList
        n_users = len(user_list)
        # NOTE: tradução literal de reshape([userList.isInROI], nUsers, []) e
        # isInRoi(:,1) do Vienna (ordem de coluna do MATLAB).
        flat = np.concatenate([np.asarray(u.isInROI).ravel() for u in user_list])
        is_in_roi = flat.reshape((n_users, -1), order="F")[:, 0].astype(bool)
        users_to_discard = np.flatnonzero(~is_in_roi)

        # remove latências de usuários fora da ROI
        if users_to_discard.size > 0:
            latency = np.delete(latency, users_to_discard, axis=0)

        # usuários inativos durante toda a simulação
        empty = np.vectorize(isempty, otypes=[bool])(latency) if latency.size else np.zeros(latency.shape, bool)
        rows = np.flatnonzero(np.any(empty, axis=1)) if empty.size else np.array([], dtype=int)
        if rows.size > 0:
            rows_to_discard = np.array([r for r in rows if np.all(empty[r, :])], dtype=int)
            if rows_to_discard.size > 0:
                result.DL = np.delete(result.DL, rows_to_discard, axis=0)
                result.DLBestCQI = np.delete(result.DLBestCQI, rows_to_discard, axis=0)

        return result

    def show_all_plots(self) -> None:
        # se os resultados de rede foram salvos, plota a cena inicial
        if self._is_network_saved():
            self.networkResults.plot_all_network_elements(0)

        self.plot_user_throughput_ecdf()
        self.plot_user_lite_sinr_ecdf()
        self.plot_user_effective_sinr_ecdf()
        self.plot_user_bler()
        self.plot_user_wideband_sinr()

        # ECDF de latência se algum usuário não for full buffer
        for user_param in self.params.userParameters.values():
            if user_param.trafficModel.type != TrafficModelType.FullBuffer:
                self.plot_user_latency_ecdf()
                break

    def plot_user_bler(self) -> None:
        """BLER médio por usuário."""
        import matplotlib.pyplot as plt

        bler_values = np.array(self.BLER.DL, dtype=float)
        rows_of_unscheduled = np.all(bler_values == 0, axis=1)

        # zeros -> NaN (slots não agendados / fora da ROI)
        bler_values[bler_values == 0] = np.nan
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            user_mean_bler = np.nanmean(bler_values, axis=1)

        # usuários nunca agendados têm BLER zero; NaN para fora da ROI
        user_mean_bler[rows_of_unscheduled] = 0
        user_mean_bler = user_mean_bler[~np.isnan(user_mean_bler)]

        plt.figure()
        plt.stem(np.arange(1, user_mean_bler.size + 1), user_mean_bler)
        plt.yscale("log")
        plt.xlabel("User Nr")
        plt.ylabel("Average BLER")
        plt.title("User BLER")

    def plot_user_throughput_ecdf(self) -> None:
        """ECDF do throughput dos usuários em Mbit/s."""
        import matplotlib.pyplot as plt

        thr = self.userThroughputMBitPerSec
        if not isempty(thr.DL):
            plt.figure()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                my_ecdf(np.nanmean(thr.DL, axis=1))
                my_ecdf(np.nanmean(thr.DLBestCQI, axis=1))
            plt.xlabel("Throughput (Mbit/s)")
            plt.ylabel("ECDF")
            plt.title("User Throughput")
            plt.legend(["DLFeedback", "DLbestCQI"], loc="lower right")
        else:
            warnings.warn("Throughput results will not be shown since there are no active users.")

    def plot_user_effective_sinr_ecdf(self) -> None:
        """ECDF do SINR efetivo dos usuários (por codeword)."""
        import matplotlib.pyplot as plt

        plt.figure()
        eff = np.asarray(self.effectiveSinr.DL, dtype=float)
        if eff.ndim == 2:
            eff = eff[:, :, None]

        # usuários agendados ao menos uma vez
        non_nan_dl = np.sum(np.sum(~np.isnan(eff), axis=2), axis=1)
        non_nan_dl[non_nan_dl != 0] = 1
        non_nan_dl_reduced = eff[np.mod(non_nan_dl, 2).astype(bool), :, :]

        codeword_list_dl = []
        for i in range(eff.shape[1]):
            if not np.all(np.isnan(non_nan_dl_reduced[:, i, :])):
                my_ecdf(non_nan_dl_reduced[:, i, :].ravel(order="F"))
                codeword_list_dl.append(f"DL codeword{i + 1}")

        plt.xlabel("SINR (dB)")
        plt.ylabel("ECDF")
        plt.title("Effective User SINR")
        plt.legend(codeword_list_dl, loc="lower right")

    def plot_user_latency_ecdf(self) -> None:
        """ECDF da latência dos pacotes de todos os usuários."""
        import matplotlib.pyplot as plt

        latency_cells = np.asarray(self.transmissionLatency, dtype=object)
        packets_latency = latency_cells.ravel(order="F")
        values = [np.asarray(c, dtype=float).ravel() for c in packets_latency if not isempty(c)]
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
        plt.title("Packet Latency")

    @staticmethod
    def estimate_result_size(params: Any) -> float:
        """Tamanho estimado (bytes) do resultado completo (sem networkResults)."""
        mem = 0

        n_users = 0
        for upa in params.userParameters.values():
            n_users += upa.get_estimated_user_count(params)

        n_bs = 0
        for bpa in params.baseStationParameters.values():
            n_bs += bpa.get_estimated_base_station_count(params)
        n_ant = n_bs

        n_slots_total = params.time.nSlotsTotal
        n_slots_per_chunk = params.time.slotsPerChunk
        n_chunks = params.time.numberOfChunks
        feedback_delay = params.time.feedbackDelay
        n_valid_slots_total = (n_slots_per_chunk - feedback_delay) * n_chunks

        # pior caso de segmentos
        n_segments_total = n_slots_total
        # todos os usuários na ROI
        n_users_roi = n_users

        mem += n_users * n_slots_total * 2      # SINR efetivo
        mem += n_users * n_slots_total * 2      # BS associada
        mem += n_users * n_slots_total * 2      # BLER
        mem += n_users_roi * n_valid_slots_total * 2  # throughput

        save = params.save
        if save.losMapUEAnt:
            mem += n_ant * n_users * n_segments_total
        if save.isIndoor:
            mem += n_users * n_slots_total
        if save.antennaBsMapper:
            mem += n_ant * 2
        if save.pathlossTableUEAnt:
            mem += n_ant * n_users * n_segments_total
        if save.macroscopicFadingUEAnt:
            mem += n_ant * n_users * n_segments_total
        if save.wallLoss:
            mem += n_ant * n_users * n_segments_total
        if save.shadowFading:
            mem += n_ant * n_users * n_segments_total
        if save.antennaGain:
            mem += n_ant * n_users * n_segments_total
        if save.feedback:
            mem += n_users * n_slots_total
        if save.userScheduling:
            mem += n_users * n_slots_total

        mem *= 8
        mem += ResultsSuperclass.estimate_snr_result_size(params)
        return mem
