"""Equivalente a simulation.ChunkSimulation (Vienna 5G SL Simulator).

Convenção de índices (0-based): iSlot, iSegment, iUE/iUser, iBS, iAntenna,
iRBFreq, ``chunkId``, ``user.id`` e os valores em
``cellManager.userToBSassignment`` são todos 0-based. Esses índices são
repassados assim para scheduler, feedback, LPM, traffic model e antenas.
"""
from __future__ import annotations

import warnings
from typing import Any, Callable, Optional

import numpy as np

from ._stubs import (
    AnalogPrecoderSuperclass,
    BaseStationScheduling,
    Blockage,
    CellAssociation,
    CompositeBasestation,
    CompositeBsTech,
    Container,
    LinkPerformanceModel,
    MiesmAverager,
    NetworkElementWithPosition,
    PathLossManagement,
    QoSAwareScheduler,
    Scheduler,
    ShadowFadingMapLinearFiltering,
    ZeroForcing,
    dBto,
    todB,
)
from ._utils import Struct, dl, isempty
from .chunk_config import ChunkConfig
from .chunk_result import ChunkResult
from .results.temporary_result import TemporaryResult


def _channel_power(entry: Any, i_rb_freq: int) -> float:
    """|H(1,1,1,iRBFreq)|^2 de uma entrada do canal efetivo (struct com campo H)."""
    h = entry["H"] if isinstance(entry, dict) else entry.H
    return float(np.abs(np.asarray(h)[0, 0, 0, i_rb_freq]) ** 2)


def _min_coupling_loss_db(min_coupling: Any, bs_types: list) -> np.ndarray:
    """Equivalente a ``minimumCouplingLossdB(bsTypes)`` (dict por enum ou array 1-based)."""
    if isinstance(min_coupling, dict):
        return np.array([min_coupling[bt] for bt in bs_types], dtype=float)
    arr = np.asarray(min_coupling, dtype=float).ravel()
    # no MATLAB o enum BaseStationType (macro=1, ...) indexa o vetor (1-based)
    return arr[np.asarray([int(bt) for bt in bs_types], dtype=int) - 1]


class ChunkSimulation:
    """Roda a simulação de um chunk de tempo específico (parte principal da simulação)."""

    def __init__(self, chunkConfig: ChunkConfig) -> None:
        # container com a configuração deste chunk
        self.chunkConfig: ChunkConfig = chunkConfig

        # propriedades públicas
        self.sinrAverager: Struct = Struct(DL=None)
        self.wallLossdB: Optional[np.ndarray] = None
        self.antennaGaindB: Optional[np.ndarray] = None
        self.shadowFadingdB: Optional[np.ndarray] = None
        self.postprocessor: Any = None
        self.trace: list = []
        self.receivePowerdB: Optional[np.ndarray] = None
        self.widebandSinrdB: Optional[np.ndarray] = None
        self.pathLossTableDLUEAnt: Optional[np.ndarray] = None
        self.liteSinrDLdB: Optional[np.ndarray] = None
        self.liteSinrULdB: Optional[np.ndarray] = None
        self.liteSnrDLdB: Optional[np.ndarray] = None
        self.liteSnrULdB: Optional[np.ndarray] = None
        self.LPM: Struct = Struct(DL=None)
        self.LQM: Struct = Struct(DL=[])
        self.schedulerList: list = []
        self.baseStations: list = []
        self.users: list = []
        self.iniCache: Any = None
        self.cellManager: Any = None
        self.macroscopicFadingdB: Optional[np.ndarray] = None
        self.effectMacroscopicFadingW: Optional[np.ndarray] = None
        # [nUsers x nAntennas] array de objetos (struct com campo H)
        self.effectChannel: Optional[np.ndarray] = None
        self.pathLossManager: Any = None
        self.nUsers: int = 0
        self.isUserRoi: Optional[np.ndarray] = None

        # propriedades privadas no Vienna
        self.antennaList: list = []
        self.nAntennas: int = 0
        self.nSlots: int = 0
        self.nBaseStations: int = 0

        params = self.chunkConfig.params
        self.baseStations = list(self.chunkConfig.baseStationList)
        self.antennaList = [ant for bs in self.baseStations for ant in bs.antennaList]
        self.users = list(self.chunkConfig.userList)
        self.nAntennas = len(self.antennaList)
        self.nBaseStations = len(self.baseStations)
        self.nSlots = params.time.slotsPerChunk
        self.nUsers = len(self.users)
        self.postprocessor = params.postprocessor
        self.iniCache = self.chunkConfig.iniFactors

        # inicializa o averager
        self.sinrAverager.DL = MiesmAverager(
            params.transmissionParameters["DL"].cqiParameters,
            "dataFiles/BICM_capacity_tables_20000_realizations.mat",
            params.fastAveraging,
        )

        # inicializa propriedades
        self.chunkConfig.isNewSegment = np.zeros(self.nSlots, dtype=bool)
        self.trace = [None] * self.nSlots

    # ------------------------------------------------------------------
    # laço principal
    # ------------------------------------------------------------------
    def run_simulation(self, send_report: Callable[[tuple], None]) -> ChunkResult:
        """Roda o laço principal da simulação do chunk.

        send_report: função ``send_report(data)`` com
            data = (chunkId, nSlotsFinished, chunkFinished)
        """
        params = self.chunkConfig.params
        tp_dl = params.transmissionParameters["DL"]
        resource_grid = tp_dl.resourceGrid

        # geometria, averager, LPM, LQM e schedulers
        self._setup_per_chunk()

        # fading macroscópico
        self.calculate_macroscopic_fading()

        # ruído de cada usuário (banda toda)
        user_noise_powers_w = np.asarray(
            NetworkElementWithPosition.get_noise_power_w(self.users, resource_grid), dtype=float
        ).ravel()

        # container de small scale fading
        small_scale_container = Container(self.chunkConfig, self.antennaList, self.users, self.pathLossManager)

        # throughput temporário dos usuários para o scheduler
        user_throughput = Struct(DL=np.zeros((self.nUsers, self.nSlots)))

        # associação de célula
        self.receivePowerdB, self.widebandSinrdB = self.cellManager.set_cell_association_table(
            self.effectMacroscopicFadingW, user_noise_powers_w
        )

        temporary_result: Optional[TemporaryResult] = None

        # ---------------- laço principal (iSlot 0-based) ----------------
        for i_slot in range(self.nSlots):
            # reporta o estado do chunk (nº de slots já concluídos)
            send_report((self.chunkConfig.chunkId, i_slot, False))

            # atualiza indicador de ROI para este slot
            self.set_is_users_roi(i_slot)
            index_user_roi = np.flatnonzero(self.isUserRoi)

            # canal efetivo
            self._calculate_effective_channel(small_scale_container, i_slot)

            if self.chunkConfig.isNewSegment[i_slot]:
                # mudanças de associação e handovers
                self.cellManager.update_users_attached_to_base_stations(self.get_i_segment(i_slot))
                self._filter_pure_interference_cells(i_slot)
                self._perform_handover(i_slot)

            if not params.liteSimulation:
                # precoder analógico deste slot
                AnalogPrecoderSuperclass.calculate_analog_precoder(self.antennaList)
                # geração de novos pacotes
                self._get_new_traffic(i_slot)
                # scheduling
                self._scheduling(i_slot, user_throughput)
                # resultado temporário deste slot
                temporary_result = TemporaryResult(self)

            for i_ue in index_user_roi:
                i_ue = int(i_ue)
                i_seg = self.get_i_segment(i_slot)

                # antenas desejadas de acordo com a associação de célula
                desired = self._set_desired_antenna(i_ue, i_seg)

                # parâmetros macroscópicos
                effect_macroscopic_w = self.effectMacroscopicFadingW[:, i_ue, i_seg]

                lqm = self.LQM.DL[i_ue]
                if self.chunkConfig.isNewSegment[i_slot]:
                    lqm.update_macroscopic(effect_macroscopic_w, desired)

                user_roi = self.users[i_ue]

                # SINR lite
                self._set_lite_sinr(user_roi, i_ue, i_slot, user_noise_powers_w[i_ue],
                                    effect_macroscopic_w, desired, lqm.interferer, self.effectChannel)

                if not params.liteSimulation:
                    # small scale
                    lqm.update_small_scale(self.effectChannel[i_ue, :])

                    # SINR pós-equalização
                    post_eq_sinr_db = lqm.get_post_eq_sinr()

                    if params.useFeedback:
                        dl(user_roi.userFeedback).calculate_feedback(
                            np.arange(resource_grid.nRBFreq), i_slot, post_eq_sinr_db)

                    # link performance model
                    # postEqSinrdB(:, assignedRBs): dimensões finais colapsadas (ordem Fortran)
                    sinr = np.asarray(post_eq_sinr_db)
                    sinr2d = sinr.reshape(sinr.shape[0], -1, order="F") if sinr.ndim > 2 else np.atleast_2d(sinr)
                    assigned_rbs = dl(user_roi.scheduling).assignedRBs
                    i_bs = int(self.cellManager.userToBSassignment[i_ue, self.get_i_segment(i_slot)])
                    n_tx = int(sum(ant.nTX for ant in self.baseStations[i_bs].antennaList))
                    (thr, thr_best, eff_sinr, bler) = self.LPM.DL.calculate_throughput(
                        user_roi, sinr2d[:, assigned_rbs], i_slot, n_tx)
                    temporary_result.throughputUser.DL[i_ue] = thr
                    temporary_result.throughputUser.DLBestCQI[i_ue] = thr_best
                    temporary_result.effectiveSinr.DL[i_ue, :] = eff_sinr
                    temporary_result.BLER.DL[i_ue] = bler

            if not params.liteSimulation:
                # throughput para os algoritmos de agrupamento de usuários
                n_rb_scheduled = np.array(
                    [dl(u.scheduling).nRBscheduled for u in self.users], dtype=float)
                user_throughput.DL[:, i_slot] = temporary_result.throughputUser.DL
                user_throughput.DL[n_rb_scheduled == 0, i_slot] = 0

                # BLER para scheduler QoS aware
                self._if_store_bler(temporary_result.BLER.DL)

                # feedback aleatório para usuários da região de interferência
                sinr_dummy = np.zeros((1, resource_grid.nRBFreq, resource_grid.nRBTime))
                for i_ue in np.flatnonzero(~self.isUserRoi):
                    # NOTE: usuários da região de interferência não são
                    # totalmente simulados, só geram interferência.
                    dl(self.users[int(i_ue)].userFeedback).calculate_simplified_feedback(sinr_dummy)

                # trace deste slot
                temporary_result = temporary_result.set_temporary_slot_result(self)
                self.trace[i_slot] = temporary_result.to_struct()

        # resultado do chunk
        return ChunkResult.get_chunk_result(self)

    # ------------------------------------------------------------------
    # propriedades dependentes / índices
    # ------------------------------------------------------------------
    @property
    def nSegment(self) -> int:
        """Número total de segmentos neste chunk."""
        if self.chunkConfig.isNewSegment[0]:
            return int(np.sum(self.chunkConfig.isNewSegment))
        warnings.warn("The segments are not set yet, but the number of segments is used.")
        return 0

    def get_i_segment(self, i_slot: int) -> int:
        """Índice (0-based) do segmento do slot ``i_slot`` (0-based)."""
        return int(np.sum(self.chunkConfig.isNewSegment[: i_slot + 1])) - 1

    def get_i_slot(self, i_seg: int) -> int:
        """Índice (0-based) do primeiro slot do segmento ``i_seg`` (0-based)."""
        first_slots = np.flatnonzero(self.chunkConfig.isNewSegment)
        return int(first_slots[i_seg])

    def set_is_users_roi(self, i_slot: int) -> None:
        """Atualiza ``isUserRoi`` para o slot dado (chamar no início de cada slot)."""
        self.isUserRoi = np.array(
            [bool(np.asarray(u.isInROI).ravel()[i_slot]) for u in self.users], dtype=bool)

    # NOTE: público (como no Vienna) para permitir testes
    def calculate_macroscopic_fading(self) -> None:
        """Combina pathloss, ganho de antena, wall loss e shadow fading e aplica MCL."""
        params = self.chunkConfig.params

        # pathloss
        self.pathLossTableDLUEAnt = np.asarray(self.pathLossManager.get_pathloss_table(
            self.antennaList, self.users, self.chunkConfig.isNewSegment), dtype=float)
        # NOTE: wall loss precisa do blockage map -> depois do pathloss
        self._calculate_wall_loss()
        self._calculate_shadow_fading()
        self._calculate_antenna_gain()

        # combina
        macro_db = self.antennaGaindB - self.pathLossTableDLUEAnt - self.wallLossdB - self.shadowFadingdB

        # minimum coupling loss
        bs_types = [ant.baseStationType for ant in self.antennaList]
        min_coupling_db = -_min_coupling_loss_db(
            params.pathlossModelContainer.minimumCouplingLossdB, bs_types)
        min_coupling_db = min_coupling_db.reshape(self.nAntennas, 1, 1)

        self.macroscopicFadingdB = np.minimum(min_coupling_db, macro_db)
        self.effectMacroscopicFadingW = dBto(self.macroscopicFadingdB)

    # ------------------------------------------------------------------
    # métodos privados
    # ------------------------------------------------------------------
    def _setup_per_chunk(self) -> None:
        """Indicador de segmentos, pathloss manager, LPM, LQM e schedulers."""
        params = self.chunkConfig.params
        tp_dl = params.transmissionParameters["DL"]

        self._set_new_segment_indicator()

        # SNR/SINR lite
        self.liteSinrDLdB = np.zeros((self.nUsers, self.nSlots))
        self.liteSnrDLdB = np.zeros((self.nUsers, self.nSlots))
        self.liteSinrULdB = np.zeros((self.nUsers, self.nSlots))
        self.liteSnrULdB = np.zeros((self.nUsers, self.nSlots))

        self.pathLossManager = PathLossManagement(
            params.pathlossModelContainer, params,
            self.chunkConfig.buildingList, self.chunkConfig.wallBlockageList)
        self.cellManager = CellAssociation(self.chunkConfig)

        if not params.liteSimulation:
            # link performance model
            self.LPM.DL = LinkPerformanceModel(
                self.sinrAverager.DL, tp_dl, params.bernoulliExperiment, params.useFeedback)

            # um scheduler por estação base
            # NOTE: a pré-alocação do MATLAB (gerar um scheduler extra para a
            # última BS) não é necessária em Python.
            self.schedulerList = []
            for i_bs in range(self.nBaseStations):
                self.schedulerList.append(
                    Scheduler.generate_scheduler(params, self.baseStations[i_bs], self.sinrAverager))
                for antenna in self.baseStations[i_bs].antennaList:
                    antenna.baseStationScheduling = BaseStationScheduling(
                        tp_dl.resourceGrid.nRBFreq,
                        tp_dl.resourceGrid.nRBTime,
                        max(1, params.schedulerParameters.groupingParameters.maxGroupSize),
                        antenna.nTX)

        # um LQM por usuário (DL)
        self.LQM.DL = []
        for i_ue in range(self.nUsers):
            lqm = ZeroForcing(params, tp_dl.resourceGrid, self.chunkConfig.antennaBsMapper)
            lqm.set_link_parameters(self.antennaList, self.users[i_ue], self.iniCache)
            self.LQM.DL.append(lqm)

            feedback_dl = dl(self.users[i_ue].userFeedback)
            feedback_dl.sinrAverager = self.sinrAverager.DL
            feedback_dl.receiver = self.users[i_ue]
            feedback_dl.lqm = lqm

    def _check_if_all_users_are_static(self) -> bool:
        """True se nenhum usuário muda de posição durante o chunk."""
        for user in self.users:
            pos = np.asarray(user.positionList)
            if np.count_nonzero(pos[:, 1:] - pos[:, :-1]) != 0:
                return False
        return True

    def _set_new_segment_indicator(self) -> None:
        """Marca os slots em que algum usuário andou mais que a distância de correlação."""
        all_users_static = self._check_if_all_users_are_static()

        # o primeiro slot é sempre novo segmento
        self.chunkConfig.isNewSegment[0] = True
        first_slot_of_segment = 0
        if not all_users_static:
            max_dist = self.chunkConfig.params.maximumCorrelationDistance
            for ss in range(1, self.nSlots):
                for user in self.users:
                    pos = np.asarray(user.positionList)
                    dist = np.linalg.norm(pos[:, ss] - pos[:, first_slot_of_segment], 2)
                    if dist > max_dist:
                        first_slot_of_segment = ss
                        self.chunkConfig.isNewSegment[ss] = True
                        break

    def _calculate_effective_channel(self, small_scale_container: Any, i_slot: int) -> None:
        """Canal do enlace direto [nUsers x nAntennas] (structs com campo H)."""
        direct_channel = np.empty((self.nUsers, self.nAntennas), dtype=object)
        for i_user in range(self.nUsers):
            row = small_scale_container.get_channel_dl(self.users[i_user], self.antennaList, i_slot)
            for i_ant, entry in enumerate(row):
                direct_channel[i_user, i_ant] = entry
        self.effectChannel = direct_channel

    def _set_lite_sinr(self, user_roi, i_user, i_slot, user_noise_power_w,
                       macroscopic_w, desired, interferer, effect_channel) -> None:
        """Calcula SNR/SINR lite de DL e UL para o usuário."""
        # RB em frequência aleatório (0-based)
        i_rb_freq = np.random.randint(
            self.chunkConfig.params.transmissionParameters["DL"].resourceGrid.nRBFreq)

        self._calculate_lite_sinr_dl(desired, interferer, macroscopic_w, user_noise_power_w,
                                     effect_channel, i_user, i_slot, i_rb_freq)
        self._calculate_lite_sinr_ul(macroscopic_w[desired], desired, effect_channel,
                                     user_roi, i_user, i_slot, i_rb_freq)

    def _calculate_lite_sinr_dl(self, desired, interferer, macroscopic_fading_w, user_noise_power_w,
                                effect_channel, i_user, i_slot, i_rb_freq) -> None:
        """SNR e SINR lite de downlink para o usuário."""
        desired = np.asarray(desired, dtype=bool)
        # cópia: no MATLAB arrays são passados por valor
        interferer = np.array(interferer, dtype=bool).ravel().copy()

        # BS do tipo CompositeBsTech (spectrum scheduling)
        is_comp_bs_tech = np.array([isinstance(bs, CompositeBsTech) for bs in self.baseStations], dtype=bool)
        n_ant_bs = np.array([bs.nAnt for bs in self.baseStations], dtype=int)
        is_comp_bs_tech_ant = np.repeat(is_comp_bs_tech, n_ant_bs)

        # número de antenas por BS e mapeamento antena -> BS (0-based)
        n_ant_per_bs = np.repeat(n_ant_bs, n_ant_bs)
        ant2bs = np.repeat(np.arange(self.nBaseStations), n_ant_bs)

        # divide a potência igualmente entre tecnologias
        antweight = np.ones(self.nAntennas)
        antweight[is_comp_bs_tech_ant] = antweight[is_comp_bs_tech_ant] / n_ant_per_bs[is_comp_bs_tech_ant]

        # remove interferente da mesma BS composite (por tecnologia)
        sel = is_comp_bs_tech_ant[desired]
        if sel.size > 0 and np.all(sel):
            same_bs_mask = np.isin(ant2bs, ant2bs[desired])
            interferer[same_bs_mask] = False

        # potência do canal desejado
        des_idx = np.flatnonzero(desired)
        des_channel_power = np.array(
            [_channel_power(effect_channel[i_user, a], i_rb_freq) for a in des_idx], dtype=float)

        # potência recebida
        rx_power_w = np.array([ant.transmitPower for ant in self.antennaList], dtype=float) * macroscopic_fading_w

        # potência de sinal
        signal_power_w = np.sum(rx_power_w[desired] * des_channel_power)

        # SNR lite
        self.liteSnrDLdB[i_user, i_slot] = todB(signal_power_w / user_noise_power_w)

        # SINR lite
        if np.any(interferer):
            int_idx = np.flatnonzero(interferer)
            int_channel_power = np.array(
                [_channel_power(effect_channel[i_user, a], i_rb_freq) for a in int_idx], dtype=float)
            interference_powers_w = rx_power_w[interferer] * int_channel_power
            # pondera pela divisão de potência (soma sobre interferentes)
            interference_powers_w = interference_powers_w @ antweight[interferer]
            self.liteSinrDLdB[i_user, i_slot] = todB(
                signal_power_w / (interference_powers_w + user_noise_power_w))
        else:
            # sem interferência SINR = SNR
            self.liteSinrDLdB[i_user, i_slot] = self.liteSnrDLdB[i_user, i_slot]

    def _calculate_lite_sinr_ul(self, macroscopic_fading_w, desired, effect_channel,
                                user, i_user, i_slot, i_rb_freq) -> None:
        """SNR e SINR lite de uplink para o usuário (um interferente aleatório por célula)."""
        desired = np.asarray(desired, dtype=bool)
        des_idx = np.flatnonzero(desired)

        # potência recebida do sinal desejado (soma sobre antenas desejadas)
        des_channel_power = np.array(
            [_channel_power(effect_channel[i_user, a], i_rb_freq) for a in des_idx], dtype=float)
        signal_power_w = np.sum(user.transmitPower * macroscopic_fading_w * des_channel_power)

        # ruído wideband (soma sobre antenas desejadas)
        antenna_noise_power_w = float(np.sum(NetworkElementWithPosition.get_noise_power_w(
            [self.antennaList[a] for a in des_idx],
            self.chunkConfig.params.transmissionParameters["DL"].resourceGrid)))

        interference_w = np.zeros(self.nBaseStations)

        # remove a BS desejada do laço de interferentes
        desired_bs_index = np.asarray(self.chunkConfig.antennaBsMapper.antennaBsMap)[desired, 0]
        i_base_stations = [b for b in range(self.nBaseStations) if b != int(desired_bs_index[0])]

        i_seg = self.get_i_segment(i_slot)
        for i_bs in i_base_stations:
            attached = self.baseStations[i_bs].attachedUsers
            if not isempty(attached):
                # um usuário aleatório da célula como interferente
                n_user_cell = len(attached)
                int_user = attached[np.random.randint(n_user_cell)]

                # fading macroscópico de uplink
                int_macro_fading_w = self.effectMacroscopicFadingW[desired, int_user.id, i_seg]

                # small scale do interferente
                int_channel_power = np.array(
                    [_channel_power(effect_channel[int_user.id, a], i_rb_freq) for a in des_idx], dtype=float)

                interference_w[i_bs] = np.sum(int_user.transmitPower * int_channel_power * int_macro_fading_w)

        self.liteSnrULdB[i_user, i_slot] = todB(signal_power_w / antenna_noise_power_w)
        self.liteSinrULdB[i_user, i_slot] = todB(
            signal_power_w / (np.sum(interference_w) + antenna_noise_power_w))

    def _filter_pure_interference_cells(self, i_slot: int) -> None:
        """Marca as BSs que só têm usuários da região de interferência (setIsRoi)."""
        i_seg = self.get_i_segment(i_slot)
        uta = np.asarray(self.cellManager.userToBSassignment)

        # BSs com usuários mas sem usuários na ROI
        interference_bs = np.setdiff1d(uta[:, i_seg], uta[self.isUserRoi, i_seg])

        for i_bs in range(self.nBaseStations):
            bs = self.baseStations[i_bs]
            # NOTE: o Vienna indexa isInROI da antena com o índice do segmento
            if (i_bs in interference_bs) or (not np.asarray(bs.antennaList[0].isInROI).ravel()[i_seg]):
                bs.set_is_roi(False, i_slot)
            else:
                bs.set_is_roi(True, i_slot)

    def _perform_handover(self, i_slot: int) -> None:
        """Limpa feedback e atualiza precoders de usuários que trocaram de BS."""
        i_seg = self.get_i_segment(i_slot)
        is_first_slot = i_seg == 0
        uta = self.cellManager.userToBSassignment

        for i_ue in range(self.nUsers):
            i_new_bs = int(uta[i_ue, i_seg])
            if is_first_slot or i_new_bs != int(uta[i_ue, i_seg - 1]):
                feedback_dl = dl(self.users[i_ue].userFeedback)
                # limpa buffer de feedback
                feedback_dl.reset()

                # novos precoders
                new_bs = self.baseStations[i_new_bs]
                if not isinstance(new_bs, CompositeBasestation):
                    feedback_dl.precoder = dl(new_bs.precoder)
                    feedback_dl.transmitter = new_bs.antennaList
                else:
                    i_sub_bs = int(self.cellManager.userToSubBSassignment[i_ue, i_seg])
                    feedback_dl.precoder = dl(new_bs.subBaseStationList[i_sub_bs].precoder)
                    feedback_dl.transmitter = new_bs.subBaseStationList[i_sub_bs].antennaList

    def _set_desired_antenna(self, i_ue: int, i_segment: int) -> np.ndarray:
        """[nAntennas] bool: antenas desejadas do usuário neste segmento."""
        desired = np.zeros(self.nAntennas, dtype=bool)

        bb = int(self.cellManager.userToBSassignment[i_ue, i_segment])
        ant_indices = np.asarray(
            self.chunkConfig.antennaBsMapper.get_global_antenna_indices(bb), dtype=int).ravel()

        user = self.users[i_ue]
        clear = np.array([self.antennaList[a].technology != user.technology for a in ant_indices], dtype=bool)
        clear = clear | np.array(
            [self.antennaList[a].numerology != user.numerology for a in ant_indices], dtype=bool)
        ant_indices = ant_indices[~clear] if ant_indices.size else ant_indices

        desired[ant_indices] = True
        return desired

    def _calculate_antenna_gain(self) -> None:
        """Ganhos de antena para todos os enlaces e segmentos."""
        n_seg = self.nSegment
        self.antennaGaindB = np.zeros((self.nAntennas, self.nUsers, n_seg))
        for i_ant in range(self.nAntennas):
            for i_seg in range(n_seg):
                self.antennaGaindB[i_ant, :, i_seg] = np.asarray(
                    self.antennaList[i_ant].gain(self.users, self.get_i_slot(i_seg), i_seg)).ravel()

    def _calculate_wall_loss(self) -> None:
        """Calcula ``wallLossdB`` [nAntennas x nUsers x nSegment]."""
        n_seg = self.nSegment
        if not isempty(self.chunkConfig.buildingList) or not isempty(self.chunkConfig.wallBlockageList):
            ordered_wall_list = Blockage.get_ordered_wall_list(
                self.chunkConfig.buildingList, self.chunkConfig.wallBlockageList)
            losses = np.array([w.loss for w in ordered_wall_list], dtype=float)
            # blockageMapUserAntennas: [nAntennas x nUsers x nWalls x nSegment]
            blockage_map = np.asarray(self.pathLossManager.blockageMapUserAntennas, dtype=float)
            blockage_map = blockage_map.reshape(self.nAntennas, self.nUsers, losses.size, n_seg, order="F")
            wall_loss = np.sum(blockage_map * losses.reshape(1, 1, -1, 1), axis=2)
            self.wallLossdB = wall_loss.reshape(self.nAntennas, self.nUsers, n_seg)
        else:
            self.wallLossdB = np.zeros((self.nAntennas, self.nUsers, n_seg))

        # limita ao wall loss máximo
        self.wallLossdB = np.minimum(
            self.chunkConfig.params.pathlossModelContainer.maximumWallLossdB, self.wallLossdB)

    def _calculate_shadow_fading(self) -> None:
        """Calcula ``shadowFadingdB`` [nAntennas x nUsers x nSegment]."""
        params = self.chunkConfig.params
        n_seg = self.nSegment
        sf = params.shadowFading
        if sf.on:
            resolution = sf.resolution
            interference_region = params.regionOfInterest.interferenceRegion
            # NOTE: x/y trocados como no Vienna
            size_x = int(np.ceil(interference_region.ySpan / resolution))
            size_y = int(np.ceil(interference_region.xSpan / resolution))

            sfm = ShadowFadingMapLinearFiltering(size_x, size_y, self.nAntennas, resolution,
                                                 sf.mapCorr, sf.meanSFV, sf.stdDevSFV, sf.decorrDist)

            # [3 x nSlots*nUsers] (blocos por usuário, como [users.positionList])
            user_position = np.concatenate([np.asarray(u.positionList) for u in self.users], axis=1)
            self.shadowFadingdB = np.zeros((self.nAntennas, self.nUsers, n_seg))
            for i_antenna in range(self.nAntennas):
                x = user_position[0, :] - interference_region.xMin
                y = user_position[1, :] - interference_region.yMin
                sfv_db = np.asarray(sfm.get_pathloss_point(x, y, i_antenna))
                sfv_db = np.reshape(sfv_db, (params.time.slotsPerChunk, self.nUsers), order="F").T
                # slot -> segmento
                self.shadowFadingdB[i_antenna, :, :] = sfv_db[:, self.chunkConfig.isNewSegment]
        else:
            self.shadowFadingdB = np.zeros((self.nAntennas, self.nUsers, n_seg))

    def _get_new_traffic(self, i_slot: int) -> None:
        """Verifica, para cada usuário, se um novo pacote deve ser gerado."""
        for user in self.users:
            user.trafficModel.check_new_packet(i_slot)

    def _scheduling(self, i_slot: int, user_throughput: Struct) -> None:
        """Chama o scheduler de cada estação base."""
        i_segment = self.get_i_segment(i_slot)
        macro_fading_power = self.effectMacroscopicFadingW[:, :, i_segment]

        for i_bs in range(self.nBaseStations):
            bs = self.baseStations[i_bs]
            self.schedulerList[i_bs].update_attached_users(bs.attachedUsers)

            if bs.isRoi:
                # throughput histórico: slots 0..iSlot-1
                self.schedulerList[i_bs].schedule_dl(
                    i_slot, self.effectChannel, macro_fading_power, self.antennaList,
                    user_throughput.DL[:, :i_slot])
            else:
                # scheduling simplificado da região de interferência
                self.schedulerList[i_bs].schedule_dl_dummy()

    def _if_store_bler(self, temporary_bler_result: np.ndarray) -> None:
        """Salva BLER no scheduler quando ele é QoS aware."""
        for i_bs in range(self.nBaseStations):
            if isinstance(self.schedulerList[i_bs], QoSAwareScheduler):
                self.schedulerList[i_bs].blerBuffer = temporary_bler_result
