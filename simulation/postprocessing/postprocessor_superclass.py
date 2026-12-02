"""Equivalente a simulation.postprocessing.PostprocessorSuperclass (Vienna 5G SL Simulator).

Responsável por 1) extrair os resultados desejados para o ChunkResult e
2) combinar os ChunkResults no objeto de resultado final.

NOTE: assume-se que o número de usuários é constante em todos os chunks.
Índices de slot/segmento/chunk são 0-based.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from .._utils import Struct, cell2mat, copy_handle, hcat


class PostprocessorSuperclass(ABC):
    """Classe base de todos os postprocessors (não instanciável)."""

    # ------------------------------------------------------------------
    # métodos abstratos (implementados como @staticmethod nas subclasses)
    # ------------------------------------------------------------------
    @staticmethod
    @abstractmethod
    def combine_results(chunk_result_list: list) -> Any:
        """Cria o resultado a partir de todos os chunk results."""

    @staticmethod
    @abstractmethod
    def collect_network_setup(simulation_object: Any) -> Any:
        """Coleta BSs, usuários, ... para processamento/plot posterior."""

    @staticmethod
    @abstractmethod
    def estimate_result_size(params: Any) -> float:
        """Tamanho estimado dos resultados em bytes."""

    # aliases camelCase (compatibilidade com código que ainda chama os nomes do Vienna,
    # ex.: parameters.Parameters.check_parameters -> postprocessor.estimateResultSize)
    @classmethod
    def combineResults(cls, chunk_result_list: list) -> Any:
        return cls.combine_results(chunk_result_list)

    @classmethod
    def collectNetworkSetup(cls, simulation_object: Any) -> Any:
        return cls.collect_network_setup(simulation_object)

    @classmethod
    def estimateResultSize(cls, params: Any) -> float:
        return cls.estimate_result_size(params)

    # ------------------------------------------------------------------
    # extratores estáticos
    # ------------------------------------------------------------------
    @staticmethod
    def extract_user_throughput(chunk_result_list: list) -> Struct:
        """Throughput dos usuários: DL/DLBestCQI [nUserROI x nSlotsValidTotal] em bit."""
        params = chunk_result_list[0].params
        feedback_delay = params.time.feedbackDelay
        slots_per_chunk = params.time.slotsPerChunk

        # slots antes do feedback estar disponível são descartados em cada chunk
        valid_slots_per_chunk = slots_per_chunk - feedback_delay
        n_slots_total = valid_slots_per_chunk * params.time.numberOfChunks

        n_user = np.atleast_1d(chunk_result_list[0].trace[0].throughputUser.DL).size

        is_in_roi = np.zeros((n_slots_total, n_user), dtype=bool)

        dl_thr = np.full((n_user, n_slots_total), np.nan)
        dl_best = np.full((n_user, n_slots_total), np.nan)

        tt = 0
        for i_chunk in range(params.time.numberOfChunks):
            chunk = chunk_result_list[i_chunk]
            # usuários ficam na ROI ou região de interferência?
            flat = np.concatenate([np.asarray(u.isInROI).ravel() for u in chunk.networkSetup.userList])
            is_in_roi_total = flat.reshape((slots_per_chunk, n_user), order="F")
            start = i_chunk * valid_slots_per_chunk
            is_in_roi[start:start + valid_slots_per_chunk, :] = is_in_roi_total[feedback_delay:, :]

            # os primeiros 'feedbackDelay' slots são descartados
            for ss in range(feedback_delay, slots_per_chunk):
                dl_thr[:, tt] = np.asarray(chunk.trace[ss].throughputUser.DL).ravel()
                dl_best[:, tt] = np.asarray(chunk.trace[ss].throughputUser.DLBestCQI).ravel()
                tt += 1

        if not np.all(np.all(is_in_roi, axis=0) | ~np.any(is_in_roi, axis=0)):
            raise NotImplementedError(
                "Result handling for users that move from the ROI to the interference region "
                "is not implemented yet.")

        # remove usuários da região de interferência
        keep = is_in_roi[0, :]
        return Struct(DL=dl_thr[keep, :], DLBestCQI=dl_best[keep, :])

    @staticmethod
    def extract_effective_sinr(chunk_result_list: list) -> Struct:
        """SINR efetivo: DL [nUser x nCodeword x nSlotsTotal]."""
        params = chunk_result_list[0].params
        n_slots_total = params.time.slotsPerChunk * params.time.numberOfChunks
        n_user = chunk_result_list[0].nUser
        first = np.asarray(chunk_result_list[0].trace[0].effectiveSinr.DL)
        n_codeword = first.shape[1] if first.ndim > 1 else 1

        eff = np.zeros((n_user, n_codeword, n_slots_total))
        i_slot = 0
        for i_chunk in range(params.time.numberOfChunks):
            for i_slot_chunk in range(params.time.slotsPerChunk):
                eff[:, :, i_slot] = np.asarray(
                    chunk_result_list[i_chunk].trace[i_slot_chunk].effectiveSinr.DL).reshape(n_user, n_codeword)
                i_slot += 1
        return Struct(DL=eff)

    @staticmethod
    def extract_bler(chunk_result_list: list) -> Struct:
        """BLER: DL [nUser x nSlotsTotal]."""
        params = chunk_result_list[0].params
        n_time = params.time.slotsPerChunk * params.time.numberOfChunks
        n_user = chunk_result_list[0].nUser
        bler = np.zeros((n_user, n_time))

        tt = 0
        for nn in range(params.time.numberOfChunks):
            for ss in range(params.time.slotsPerChunk):
                bler[:, tt] = np.asarray(chunk_result_list[nn].trace[ss].BLER.DL).ravel()
                tt += 1
        return Struct(DL=bler)

    @staticmethod
    def extract_lite_sinr_and_snr(chunk_result_list: list):
        """Retorna (liteSinrDLdB, liteSinrULdB, liteSnrDLdB, liteSnrULdB) [nUserRoi x nSlotsTotal]."""
        lite_sinr_dl = np.concatenate([c.liteSinrDLdB for c in chunk_result_list], axis=1)
        lite_sinr_ul = np.concatenate([c.liteSinrULdB for c in chunk_result_list], axis=1)
        lite_snr_dl = np.concatenate([c.liteSnrDLdB for c in chunk_result_list], axis=1)
        lite_snr_ul = np.concatenate([c.liteSnrULdB for c in chunk_result_list], axis=1)
        return lite_sinr_dl, lite_sinr_ul, lite_snr_dl, lite_snr_ul

    @staticmethod
    def extract_wideband_sinr(chunk_result_list: list) -> np.ndarray:
        """SINR wideband [nUser x nSegmentsTotal]."""
        return np.concatenate([np.atleast_2d(c.widebandSinrdB) for c in chunk_result_list], axis=1)

    @staticmethod
    def extract_is_new_segment(chunk_result_list: list) -> np.ndarray:
        """[nSlotsTotal] bool: slot é o primeiro de um segmento."""
        return np.concatenate([np.asarray(c.isNewSegment).ravel() for c in chunk_result_list])

    @staticmethod
    def extract_transmission_latency(chunk_result_list: list) -> np.ndarray:
        """[nUser x nChunk] array de objetos com as latências de cada usuário."""
        params = chunk_result_list[0].params
        n_chunk_total = params.time.numberOfChunks
        n_user = chunk_result_list[0].nUser

        transmission_latency = np.empty((n_user, n_chunk_total), dtype=object)
        for cc in range(n_chunk_total):
            latencies = chunk_result_list[cc].transmissionLatency
            for uu in range(n_user):
                transmission_latency[uu, cc] = latencies[uu]
        return transmission_latency

    @staticmethod
    def extract_user_to_bs_assignment(chunk_result_list: list) -> np.ndarray:
        """[nUsers x nSegmentsTotal] índice (0-based) da BS associada."""
        return np.concatenate([np.atleast_2d(c.userToBSassignment) for c in chunk_result_list], axis=1)

    @staticmethod
    def _iter_traces(chunk_result_list: list):
        params = chunk_result_list[0].params
        for i_chunk in range(params.time.numberOfChunks):
            for i_slot in range(params.time.slotsPerChunk):
                yield chunk_result_list[i_chunk].trace[i_slot]

    @staticmethod
    def extract_post_eq_sinr(chunk_result_list: list) -> Any:
        """SINR pós-equalização (linear): cell2mat de [nUser x nSlotsTotal]."""
        params = chunk_result_list[0].params
        n_user = chunk_result_list[0].nUser
        cells = np.empty((n_user, params.time.nSlotsTotal), dtype=object)
        for i_slot_total, trace in enumerate(PostprocessorSuperclass._iter_traces(chunk_result_list)):
            for uu in range(n_user):
                cells[uu, i_slot_total] = trace.postEqualizationSinr[uu]
        return cell2mat(cells)

    @staticmethod
    def _concat_per_user(chunk_result_list: list, field: str) -> list:
        """Equivalente ao ``strcat`` célula a célula do Vienna: concatena horizontalmente por usuário."""
        n_user = chunk_result_list[0].nUser
        out: list = [None] * n_user
        for trace in PostprocessorSuperclass._iter_traces(chunk_result_list):
            values = getattr(trace, field)
            for uu in range(n_user):
                out[uu] = hcat(out[uu], values[uu])
        return out

    @staticmethod
    def extract_post_eq_signal(chunk_result_list: list) -> list:
        """[nUser] potência de sinal pós-equalização por RB agendado (linear)."""
        return PostprocessorSuperclass._concat_per_user(chunk_result_list, "postEqualizationPowerPerRb")

    @staticmethod
    def extract_post_eq_noise(chunk_result_list: list) -> list:
        """[nUser] potência de ruído pós-equalização por RB agendado (linear)."""
        return PostprocessorSuperclass._concat_per_user(chunk_result_list, "postEqualizationNoisePowerPerRb")

    @staticmethod
    def extract_post_eq_ini(chunk_result_list: list) -> list:
        """[nUser] potência de INI pós-equalização por RB agendado (linear)."""
        return PostprocessorSuperclass._concat_per_user(chunk_result_list, "iniPowerPerRb")

    @staticmethod
    def extract_post_eq_interference(chunk_result_list: list) -> list:
        """[nUser] potência de interferência inter-celular pós-equalização (linear)."""
        return PostprocessorSuperclass._concat_per_user(chunk_result_list, "interferencePowerPerRb")

    @staticmethod
    def extract_post_eq_sic_power(chunk_result_list: list) -> list:
        """[nUser] potência de interferência SIC pós-equalização (linear)."""
        return PostprocessorSuperclass._concat_per_user(chunk_result_list, "sicPowerPerRb")

    @staticmethod
    def extract_post_eq_inter_layer_interference(chunk_result_list: list) -> list:
        """[nUser] potência de interferência inter-camada pós-equalização (linear)."""
        return PostprocessorSuperclass._concat_per_user(chunk_result_list, "interLayerInterfererencePowerPerRb")

    @staticmethod
    def extract_feedback(chunk_result_list: list) -> Struct:
        """Feedback: DL [nUser x nSlotsTotal] (array de objetos/structs)."""
        params = chunk_result_list[0].params
        n_user = chunk_result_list[0].nUser
        cells = np.empty((n_user, params.time.nSlotsTotal), dtype=object)
        for tt, trace in enumerate(PostprocessorSuperclass._iter_traces(chunk_result_list)):
            for uu in range(n_user):
                cells[uu, tt] = trace.feedback.DL[uu]
        return Struct(DL=cell2mat(cells))

    @staticmethod
    def extract_user_scheduling(chunk_result_list: list) -> Struct:
        """Sinalização do scheduler: DL [nUser x nSlotsTotal] (array de objetos)."""
        params = chunk_result_list[0].params
        n_user = chunk_result_list[0].nUser
        cells = np.empty((n_user, params.time.nSlotsTotal), dtype=object)
        for i_time, trace in enumerate(PostprocessorSuperclass._iter_traces(chunk_result_list)):
            for uu in range(n_user):
                cells[uu, i_time] = trace.userScheduling.DL[uu]
        return Struct(DL=cells)

    @staticmethod
    def extract_network_elements(chunk_result_list: list) -> Struct:
        """Extrai os elementos de rede de todos os chunks.

        Blockages são iguais em todos os chunks (salvos do primeiro). Para
        BSs e usuários as posições de todos os slots são concatenadas e, para
        usuários, também ``isInROI``.
        """
        network_elements = Struct()
        n_chunks = len(chunk_result_list)
        setup0 = chunk_result_list[0].networkSetup

        network_elements.buildingList = setup0.buildingList
        network_elements.wallBlockageList = setup0.wallBlockageList
        network_elements.streetSystemList = setup0.streetSystemList

        n_bs = len(setup0.baseStationList)
        n_ue = len(setup0.userList)

        combined_base_station_list = []
        for bb in range(n_bs):
            # NOTE: a cópia dos parâmetros de scheduling da BS não é tratada e
            # não é necessária nos resultados -> removida aqui
            for antenna in setup0.baseStationList[bb].antennaList:
                antenna.baseStationScheduling = None
            combined_base_station_list.append(copy_handle(setup0.baseStationList[bb]))

        combined_user_list = [copy_handle(setup0.userList[uu]) for uu in range(n_ue)]

        # propriedades que mudam entre chunks
        for nn in range(1, n_chunks):
            network_setup = chunk_result_list[nn].networkSetup
            for bb in range(n_bs):
                for aa, antenna in enumerate(network_setup.baseStationList[bb].antennaList):
                    comb_ant = combined_base_station_list[bb].antennaList[aa]
                    comb_ant.positionList = np.concatenate(
                        [np.asarray(comb_ant.positionList), np.asarray(antenna.positionList)], axis=1)
            for uu in range(n_ue):
                comb_user = combined_user_list[uu]
                user = network_setup.userList[uu]
                comb_user.positionList = np.concatenate(
                    [np.asarray(comb_user.positionList), np.asarray(user.positionList)], axis=1)
                comb_user.isInROI = np.concatenate(
                    [np.asarray(comb_user.isInROI), np.asarray(user.isInROI)], axis=-1)

        network_elements.baseStationList = combined_base_station_list
        network_elements.userList = combined_user_list
        return network_elements

    @staticmethod
    def extract_additional_results(chunk_result_list: list) -> Struct:
        """Extrai os resultados adicionais indicados em parameters.save."""
        pp = PostprocessorSuperclass
        save = chunk_result_list[0].params.save
        additional = Struct()

        if save.losMapUEAnt:
            additional.losMapUEAnt = pp.extract_los_map(chunk_result_list)
        if save.isIndoor:
            additional.isIndoor = pp.extract_is_indoor(chunk_result_list)
        if save.antennaBsMapper:
            additional.antennaBsMapper = pp.extract_antenna_bs_mapper(chunk_result_list)
        if save.macroscopicFadingUEAnt:
            additional.macroscopicFadingUEAntdB = pp.extract_macro_fading(chunk_result_list)
        if save.pathlossTableUEAnt:
            additional.pathlossTableUEAnt = pp.extract_pathloss_table(chunk_result_list)
        if save.wallLoss:
            additional.wallLossdB = pp.extract_wall_loss(chunk_result_list)
        if save.shadowFading:
            additional.shadowFadingdB = pp.extract_shadow_fading(chunk_result_list)
        if save.antennaGain:
            additional.antennaGaindB = pp.extract_antenna_gain(chunk_result_list)
        if save.receivePower:
            additional.receivePowerdB = pp.extract_receive_power(chunk_result_list)

        # resultados do LQM
        if save.postEqSinr:
            additional.postEqualizationSinr = pp.extract_post_eq_sinr(chunk_result_list)
        if save.postEqSignal:
            additional.postEqualizationPowerPerRb = pp.extract_post_eq_signal(chunk_result_list)
        if save.postEqNoise:
            additional.postEqualizationNoisePowerPerRb = pp.extract_post_eq_noise(chunk_result_list)
        if save.postEqIni:
            additional.iniPowerPerRb = pp.extract_post_eq_ini(chunk_result_list)
        if save.postEqInterference:
            additional.interferencePowerPerRb = pp.extract_post_eq_interference(chunk_result_list)
        if save.postEqSicPower:
            additional.sicPowerPerRb = pp.extract_post_eq_sic_power(chunk_result_list)
        if save.postEqInterLayerInterference:
            additional.interLayerInterfererencePowerPerRb = pp.extract_post_eq_inter_layer_interference(chunk_result_list)

        if save.feedback:
            additional.feedback = pp.extract_feedback(chunk_result_list)
        if save.userScheduling:
            additional.userScheduling = pp.extract_user_scheduling(chunk_result_list)

        return additional

    @staticmethod
    def extract_los_map(chunk_result_list: list) -> np.ndarray:
        """Mapa LOS (bool) concatenado ao longo dos segmentos de todos os chunks.

        NOTE: o Vienna itera ``for iChunk = numberOfChunks`` (só o último chunk)
        e pré-aloca com dimensões inconsistentes; aqui todos os chunks são
        concatenados no eixo de segmentos, mantendo o layout do chunk.
        """
        n_chunks = chunk_result_list[0].params.time.numberOfChunks
        maps = []
        for i_chunk in range(n_chunks):
            los = np.asarray(chunk_result_list[i_chunk].addition.losMapUEAnt)
            if los.ndim == 2:
                los = los[:, :, None]
            maps.append(los == 2)
        return np.concatenate(maps, axis=2)

    @staticmethod
    def extract_is_indoor(chunk_result_list: list) -> np.ndarray:
        """[nUser x nSlotsTotal] bool indicador de usuário indoor."""
        time_params = chunk_result_list[0].params.time
        n_user = chunk_result_list[0].nUser
        is_indoor = np.zeros((n_user, time_params.nSlotsTotal), dtype=bool)

        i_slot = 0
        for i_chunk in range(time_params.numberOfChunks):
            values = np.asarray(chunk_result_list[i_chunk].addition.isIndoor).astype(int) - 1
            is_indoor[:, i_slot:i_slot + time_params.slotsPerChunk] = values.reshape(
                n_user, time_params.slotsPerChunk) != 0
            i_slot += time_params.slotsPerChunk
        return is_indoor

    @staticmethod
    def extract_antenna_bs_mapper(chunk_result_list: list) -> np.ndarray:
        """Mapa antena-BS (constante entre chunks, salvo do primeiro)."""
        return chunk_result_list[0].addition.antennaBsMapper.antennaBsMap

    @staticmethod
    def _extract_segment_table(chunk_result_list: list, field: str) -> np.ndarray:
        """Concatena tabelas [nAntenna x nUser x nSegment] de todos os chunks."""
        n_segment_total = int(sum(c.nSegment for c in chunk_result_list))
        n_user = chunk_result_list[0].nUser
        n_antenna = np.shape(getattr(chunk_result_list[0].addition, field))[0]

        table = np.zeros((n_antenna, n_user, n_segment_total))
        i_segment = 0
        for i_chunk in range(chunk_result_list[0].params.time.numberOfChunks):
            chunk = chunk_result_list[i_chunk]
            n_seg = chunk.nSegment
            table[:, :, i_segment:i_segment + n_seg] = np.asarray(
                getattr(chunk.addition, field)).reshape(n_antenna, n_user, n_seg)
            i_segment += n_seg
        return table

    @staticmethod
    def extract_macro_fading(chunk_result_list: list) -> np.ndarray:
        return PostprocessorSuperclass._extract_segment_table(chunk_result_list, "macroscopicFadingUEAntdB")

    @staticmethod
    def extract_pathloss_table(chunk_result_list: list) -> np.ndarray:
        return PostprocessorSuperclass._extract_segment_table(chunk_result_list, "pathlossTableUEAnt")

    @staticmethod
    def extract_antenna_gain(chunk_result_list: list) -> np.ndarray:
        return PostprocessorSuperclass._extract_segment_table(chunk_result_list, "antennaGaindB")

    @staticmethod
    def extract_receive_power(chunk_result_list: list) -> np.ndarray:
        return PostprocessorSuperclass._extract_segment_table(chunk_result_list, "receivePowerdB")

    @staticmethod
    def extract_wall_loss(chunk_result_list: list) -> np.ndarray:
        return PostprocessorSuperclass._extract_segment_table(chunk_result_list, "wallLossdB")

    @staticmethod
    def extract_shadow_fading(chunk_result_list: list) -> np.ndarray:
        return PostprocessorSuperclass._extract_segment_table(chunk_result_list, "shadowFadingdB")

    # ------------------------------------------------------------------
    # protegido
    # ------------------------------------------------------------------
    @staticmethod
    def _collect_full_network_setup(simulation_object: Any) -> Struct:
        """Struct com a geometria de rede do chunk (ver simulation.ChunkConfig)."""
        chunk_config = simulation_object.chunkConfig
        return Struct(
            buildingList=chunk_config.buildingList,
            wallBlockageList=chunk_config.wallBlockageList,
            userList=chunk_config.userList,
            baseStationList=chunk_config.baseStationList,
            streetSystemList=chunk_config.streetSystemList,
            isNewSegment=chunk_config.isNewSegment,
        )
