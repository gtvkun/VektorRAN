"""Equivalente a scheduler.Scheduler (Vienna 5G SL Simulator).

Superclasse abstrata dos escalonadores. O escalonador aloca recursos físicos
(resource blocks do resource grid) aos usuários associados à sua estação
base. Cada RB é a unidade de escalonamento para a qual um usuário, potência,
precoder, CQI e número de codewords diferentes podem ser escolhidos.

Convenções do porte (ver também scheduler._utils):
    - IDs de usuário/antena 0-based; ``-1`` = nenhum usuário.
    - Índices lineares de RB 0-based em ordem Fortran (column-major).
    - ``iSlot``/``currentTime`` são repassados sem alteração (o porte de
      ``parameters.transmissionParameters`` mantém o slot 1-based).
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from parameters.setting.scheduler_type import SchedulerType
from parameters.setting.spectrum_scheduler_type import SpectrumSchedulerType
from precoders.precoder_random import PrecoderRandom

from ._utils import find_f, lin_get, lin_set, obj_full
from ._stubs import is_basestation, is_composite_basestation
from .noma_scheduler import NomaScheduler


class Scheduler(ABC):
    """Superclasse abstrata dos escalonadores."""

    def __init__(self, params, attachedBS, sinrAverager, maxUserGroupSize):
        """Construtor da superclasse de todos os escalonadores.

        input:
            params:           parameters.Parameters
            attachedBS:       networkElements.bs.BaseStation
            sinrAverager:     tools.MiesmAverager (objeto com campo DL)
            maxUserGroupSize: tamanho máximo do grupo de usuários
        """
        # lista de usuários servidos por este escalonador
        self.attachedUsers = []

        # inicialização geral
        self.attachedBS = attachedBS
        self.maxUserGroupSize = maxUserGroupSize
        self.sinrAverager = sinrAverager.DL

        # escalonador NOMA
        self.nomaScheduler = NomaScheduler(params, sinrAverager.DL)

        # copia configuração
        self.feedbackDelay = params.time.feedbackDelay
        self.useHARQ = params.useHARQ
        self.transmissionParameters = params.transmissionParameters

    # ------------------------------------------------------------------ abstract
    @abstractmethod
    def schedule_dl(self, iSlot, channelContainer, macroscopicChannel, antennaList, userThroughput):
        """Aloca recursos aos usuários conforme a estratégia de escalonamento."""

    # ---------------------------------------------------------------- protected
    def schedule_dl_common(self, currentTime=None):
        """Define a informação de escalonamento dependente (DL).

        Distribui a potência uniformemente, define nLayers, nCodewords, CQI e
        precoder conforme o feedback e sinaliza tudo para usuários e BS.
        """
        maxNCodewords = self.transmissionParameters.DL.layerMapping.maxNCodewords
        nUser = len(self.attachedUsers)

        # alocação de potência
        self.set_power_allocation()

        # Lazy import para evitar import circular
        from .qos_aware_scheduler import QoSAwareScheduler

        userAllocation = self.attachedBS.antennaList[0].baseStationScheduling.userAllocation
        for iUser in range(nUser):
            user = self.attachedUsers[iUser]
            optimumCQI = np.zeros(maxNCodewords, dtype=int)

            # sinaliza alocação ao usuário e obtém índices dos RBs
            user.scheduling.DL.set_user_allocation(userAllocation, user.id)
            assignedRBs = user.scheduling.DL.assignedRBs

            # feedback deste usuário
            feedback = user.userFeedback.DL.get_data()
            nLayers, nCodeword = self.transmissionParameters.DL.layerMapping.decide_for_n_layer(feedback.rankIndicator)

            if user.scheduling.DL.nRBscheduled:
                if feedback.isValid:
                    codewordRV = user.scheduling.DL.harqCodewordRV
                    estCQI = np.asarray(feedback.estimatedCQI)
                    nCodewords = estCQI.shape[2] if estCQI.ndim >= 3 else 1
                    # NOTA: mesmo CQI para cada codeword
                    optimumCQI = self.get_optimum_cqi(estCQI, assignedRBs, self.transmissionParameters.DL,
                                                      self.sinrAverager, codewordRV)

                    # HARQ: usa o CQI da transmissão original
                    for iCW in range(nCodewords):
                        if codewordRV[iCW] > 0:
                            # fiel ao Vienna: substitui o vetor inteiro por um escalar
                            optimumCQI = np.atleast_1d(user.scheduling.DL.get_user_cqi(self.feedbackDelay, iCW))

                    if isinstance(self, QoSAwareScheduler) and self.useRoubstCQI[iUser]:
                        # CQI mais robusto para usuários com baixa confiabilidade
                        optimumCQI = np.array(optimumCQI, copy=True)
                        optimumCQI[optimumCQI > 1] = optimumCQI[optimumCQI > 1] - 1
                else:
                    # sem feedback válido -> configuração mais robusta
                    optimumCQI = np.ones(maxNCodewords, dtype=int)

            # sinalização do usuário
            user.scheduling.DL.CQI = optimumCQI
            user.scheduling.DL.nCodeword = nCodeword
            user.scheduling.DL.nLayer = nLayers
            # precoder
            self.set_precoder_dl(assignedRBs, feedback, user)
            user.scheduling.DL.set_user_scheduling(self.useHARQ)

        # escalonamento NOMA - pode sobrescrever o escalonamento
        self.nomaScheduler.scheduling_noma_common(self.attachedBS)

    def set_power_allocation(self):
        """Distribui a potência uniformemente (transmitPower/nRBFreq) nos RBs usados."""
        nRBFreq = self.transmissionParameters.DL.resourceGrid.nRBFreq
        for iAntenna in self.attachedBS.antennaList:
            bss = iAntenna.baseStationScheduling
            # IDs 0-based: "> 0" do MATLAB vira ">= 0"
            mask = bss.rbGridMask & ((bss.userAllocation[:, :, 0] >= 0) | bool(iAntenna.alwaysOn))
            bss.powerAllocation[mask] = iAntenna.transmitPower / nRBFreq

    def update_harq_mask_dl(self, activeUEs):
        """Reserva RBs para retransmissões HARQ (atualiza rbGridMask).

        output:
            allocatedRB: índices lineares (0-based, Fortran) de RBs já alocados
            harqUsers:   lista de usuários que precisam de retransmissão
        """
        harqUsers = []
        allocatedRB = np.zeros(0, dtype=int)

        if self.useHARQ:
            for ue in activeUEs:
                feedback = ue.userFeedback.DL.get_data()
                if feedback.isValid:
                    userRVs = ue.scheduling.DL.initiate_retransmission(feedback.ack)
                    if np.any(np.asarray(userRVs) > 0):
                        retransmissionRBs = ue.scheduling.DL.get_user_allocation(self.feedbackDelay)
                        for iAntenna in self.attachedBS.antennaList:
                            # NOTA: fiel ao Vienna 1.4 - escreve o ID em
                            # powerAllocation (provável bug; o esperado seria userAllocation)
                            lin_set(iAntenna.baseStationScheduling.powerAllocation, retransmissionRBs, ue.id)
                        harqUsers.append(ue)

            # rbGridMask
            allocatedRB = find_f(self.attachedBS.antennaList[0].baseStationScheduling.userAllocation != -1)
            for iAntenna in self.attachedBS.antennaList:
                lin_set(iAntenna.baseStationScheduling.rbGridMask, allocatedRB, False)

        return allocatedRB, harqUsers

    def reset_harq_mask_dl(self, allocatedRB, unusedRBs):
        """Restaura a máscara do grid após a alocação de todos os usuários."""
        if self.useHARQ:
            for iAntenna in self.attachedBS.antennaList:
                lin_set(iAntenna.baseStationScheduling.rbGridMask, allocatedRB, True)
                lin_set(iAntenna.baseStationScheduling.rbGridMask, unusedRBs, False)

    def get_active_users(self):
        """Retorna os usuários com dados no buffer de tráfego."""
        if len(self.attachedUsers) > 0:
            return [u for u in self.attachedUsers if bool(u.trafficModel.isActive)]
        return []

    # ------------------------------------------------------------------- public
    def get_user_with_id(self, id):
        """Retorna o usuário associado a esta BS com o ID dado."""
        matches = [u for u in self.attachedBS.attachedUsers if u.id == id]
        return matches[0] if len(matches) == 1 else matches

    def update_attached_users(self, newUserList):
        """Atualiza a propriedade attachedUsers."""
        self.attachedUsers = list(newUserList) if newUserList is not None else []

    def schedule_dl_dummy(self):
        """Escalonador simplificado para BSs da região de interferência.

        RBs alocados aleatoriamente, potência transmitPower/nRBFreq,
        precoder aleatório. Sem tráfego nem HARQ.
        """
        nRBFreq = self.transmissionParameters.DL.resourceGrid.nRBFreq
        nRBTime = self.transmissionParameters.DL.resourceGrid.nRBTime
        nUser = len(self.attachedUsers)
        maxNCodewords = self.transmissionParameters.DL.layerMapping.maxNCodewords

        for iAntenna in self.attachedBS.antennaList:
            iAntenna.baseStationScheduling.reset(iAntenna.nTX)
            nLayers = np.ones(nRBFreq * nRBTime, dtype=int)
            prec = PrecoderRandom.calculate_random_precoder(nLayers, iAntenna.nTX)
            arr = np.empty(nRBFreq * nRBTime, dtype=object)
            for k, p in enumerate(prec):
                arr[k] = p
            iAntenna.baseStationScheduling.precoder = arr.reshape((nRBFreq, nRBTime), order='F')

        # alocação de usuários
        if nUser > 0:
            ids = np.array([u.id for u in self.attachedUsers], dtype=int)
            userAllocation = ids[np.random.randint(0, nUser, size=(nRBFreq, nRBTime))]
            for iAntenna in self.attachedBS.antennaList:
                # MATLAB: userAllocation = [nRBFreq x nRBTime] (substitui o array inteiro)
                iAntenna.baseStationScheduling.userAllocation = userAllocation.reshape(nRBFreq, nRBTime, 1).copy()
            self.set_power_allocation()

        for user in self.attachedUsers:
            user.scheduling.DL.set_user_allocation(self.attachedBS.antennaList[0].baseStationScheduling.userAllocation, user.id)
            user.scheduling.DL.nCodeword = 1
            user.scheduling.DL.nLayer = 1
            if user.scheduling.DL.nRBscheduled:
                CQI = np.ones(maxNCodewords, dtype=int)
            else:
                CQI = np.zeros(maxNCodewords, dtype=int)
            user.scheduling.DL.CQI = CQI
            user.scheduling.DL.set_user_scheduling(self.useHARQ)
            self.set_user_precoder(user, self.attachedBS)

    def set_precoder_dl(self, assignedRBs, feedback, user):
        """Define o precoder DL no baseStationScheduling para os RBs atribuídos."""
        nRB = len(assignedRBs)
        for iAntenna in range(self.attachedBS.nAnt):
            # precoders.Precoder.get_das_antenna_precoder espera índice de antena 1-based
            prec = self.attachedBS.precoder.DL.get_precoder(
                assignedRBs,
                int(user.scheduling.DL.nLayer) * np.ones(nRB, dtype=int),
                self.attachedBS.antennaList,
                feedback,
                iAntenna + 1)
            lin_set(self.attachedBS.antennaList[iAntenna].baseStationScheduling.precoder, assignedRBs, list(prec))

        # precoder no usuário
        self.set_user_precoder(user, self.attachedBS)

    # ------------------------------------------------------------------- static
    @staticmethod
    def generate_scheduler(params, attachedBS, sinrAverager):
        """Chama o construtor do tipo de escalonador em params.schedulerParameters."""
        # composite base station é tratada à parte
        if is_composite_basestation(attachedBS):
            from .spectrum_scheduler.none import None_
            from .spectrum_scheduler.static import Static
            from .spectrum_scheduler.dynamic_user import DynamicUser
            from .spectrum_scheduler.dynamic_traffic import DynamicTraffic

            sp = params.schedulerParameters.spectrumScheduler
            if sp == SpectrumSchedulerType.none:
                return None_(params, attachedBS, sinrAverager)
            elif sp == SpectrumSchedulerType.static:
                return Static(params, attachedBS, sinrAverager)
            elif sp == SpectrumSchedulerType.dynamicUser:
                return DynamicUser(params, attachedBS, sinrAverager)
            elif sp == SpectrumSchedulerType.dynamicTraffic:
                return DynamicTraffic(params, attachedBS, sinrAverager)
            raise ValueError('SCHEDULER:notDefined - SpectrumScheduler is not defined, '
                             'see parameters.setting.SpectrumSchedulerType for available options.')

        if is_basestation(attachedBS):
            from .round_robin_scheduler import RoundRobinScheduler
            from .best_cqi_scheduler import BestCQIScheduler
            from .multi_user_scheduler import MultiUserScheduler
            from .qos_aware_scheduler import QoSAwareScheduler

            st = params.schedulerParameters.type
            if st == SchedulerType.roundRobin:
                return RoundRobinScheduler(params, attachedBS, sinrAverager)
            elif st == SchedulerType.bestCqi:
                return BestCQIScheduler(params, attachedBS, sinrAverager)
            elif st == SchedulerType.multiUser:
                return MultiUserScheduler(params, attachedBS, sinrAverager)
            elif st == SchedulerType.qosAware:
                return QoSAwareScheduler(params, attachedBS, sinrAverager)
            raise ValueError('SCHEDULER:notDefined - Scheduler is not defined, '
                             'see parameters.setting.SchedulerType for available options.')

        raise ValueError('SCHEDULER:notDefined - Basestation class is not defined for scheduler to basestation '
                         'mapping, consider options specified in scheduler.Scheduler.generateScheduler')

    @staticmethod
    def set_user_precoder(user, baseStation):
        """Copia a informação de precoding da BS para o usuário.

        user.scheduling.DL.precoder: array de objetos [nRBscheduled x nAnt].
        """
        nRB = len(user.scheduling.DL.assignedRBs)
        precoder = obj_full((nRB, baseStation.nAnt), lambda: {'W': 0})
        for iAntenna in range(baseStation.nAnt):
            if user.scheduling.DL.nRBscheduled:
                precoder[:, iAntenna] = lin_get(baseStation.antennaList[iAntenna].baseStationScheduling.precoder,
                                                user.scheduling.DL.assignedRBs)
        user.scheduling.DL.precoder = precoder

    @staticmethod
    def get_optimum_cqi(cqi, assignedRBs, configUlDl, sinrAverager, rv):
        """Maior CQI que atinge o limiar de BLER quando usado em todos os RBs.

        input:
            cqi:          [nRBFreq x nRBTime x nCodewords] CQIs estimados
            assignedRBs:  índices lineares (0-based, Fortran) dos RBs
            configUlDl:   parâmetros de transmissão (layerMapping, cqiParameters, blerCurves)
            sinrAverager: tools.MiesmAverager
            rv:           [1 x nCodewords] redundancy version

        output:
            averagedCqi: [maxNCodewords] CQI por codeword (0 para codewords não usados)
        """
        averagedCqi = np.zeros(configUlDl.layerMapping.maxNCodewords, dtype=int)
        cqiParameters = configUlDl.cqiParameters
        blerCurves = configUlDl.blerCurves

        cqi = np.asarray(cqi)
        if cqi.ndim == 2:
            cqi = cqi[:, :, np.newaxis]
        rv = np.atleast_1d(rv)
        for iCodeword in range(cqi.shape[2]):
            codewordCQI = cqi[:, :, iCodeword]
            rvCW = int(rv[iCodeword])
            # CQI -> SINR mediano
            sinr = cqiParameters.cqiToSinr(lin_get(codewordCQI, assignedRBs).astype(int), rvCW)
            # SINR médio efetivo para cada CQI
            cqiSpecificSinr = sinrAverager.average(sinr, np.arange(cqiParameters.nCqi))
            # BLER para cada CQI (MATLAB: 1:nCqi -> aqui índices 0-based 0..nCqi-1)
            cqiSpecificBler = np.asarray(blerCurves.get_bler(cqiSpecificSinr, np.arange(cqiParameters.nCqi), rvCW)).reshape(-1)
            # maior CQI que satisfaz o limiar de BLER
            ok = np.flatnonzero(cqiSpecificBler <= cqiParameters.mapperBlerThreshold)
            # MATLAB: find(...,'last') - 1 (1-based) == índice 0-based. Se vazio o
            # MATLAB dá erro; aqui usamos CQI 0.
            averagedCqi[iCodeword] = int(ok[-1]) if ok.size else 0
        return averagedCqi

