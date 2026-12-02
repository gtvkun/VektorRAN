"""Equivalente a scheduler.MultiUserScheduler (Vienna 5G SL Simulator).

Escalonador para MU-MIMO. O agrupamento de usuários é feito a cada
``nConstantSlots`` slots e mantido constante nesse intervalo. Usuários sem
tráfego são removidos temporariamente do grupo. Não pode ser usado com DAS,
compartilhamento de espectro ou NOMA. Aplica beamforming Zero-Forcing; os
precoders são calculados diretamente durante o escalonamento.
"""
from __future__ import annotations

import numpy as np

from ._stubs import NetworkElementWithPosition
from ._utils import field, mldivide
from .grouping.grouping import Grouping
from .scheduler import Scheduler


def _effective_channel(effectChannel, iUser, iAnt):
    """effectChannel(iUser, iAnt) — aceita array 2-D de objetos ou lista de listas."""
    try:
        return effectChannel[iUser, iAnt]
    except (TypeError, IndexError):
        return effectChannel[iUser][iAnt]


def _precoder_as_list(precoder):
    """Converte o precoder do usuário (dict, lista ou array de objetos) em lista."""
    if isinstance(precoder, dict):
        return [precoder]
    if isinstance(precoder, np.ndarray):
        return list(precoder.ravel(order='F'))
    return list(precoder)


class MultiUserScheduler(Scheduler):
    """Escalonador multiusuário (MU-MIMO, Zero-Forcing)."""

    def __init__(self, params, attachedBS, sinrAverager):
        # tamanho máximo do grupo limitado pelo número de portas de transmissão
        maxUserGroupSize = attachedBS.antennaList[0].nTX
        super().__init__(params, attachedBS, sinrAverager, maxUserGroupSize)

        # algoritmo de agrupamento
        self.nConstantSlots = params.schedulerParameters.groupingParameters.nSlotsGroupingConstant
        # [1 x nRBFreq] cell -> lista de arrays com IDs dos usuários agrupados
        self.userGroups = [np.zeros(0, dtype=int) for _ in range(self.transmissionParameters.DL.resourceGrid.nRBFreq)]
        self.groupingAlgorithm = Grouping.generate_grouping(
            params.schedulerParameters, params.transmissionParameters.DL.resourceGrid)

    def schedule_dl(self, iSlot, effectChannel, macroFading, antennaList, userThroughput):
        """Escalonamento multiusuário conforme o algoritmo de agrupamento.

        input:
            iSlot:          índice do slot (como recebido; 1-based no Vienna)
            effectChannel:  [nUsers x nAnt] structs com campo H [nRX x nTX x 1 x nRBFreq]
            macroFading:    [nAnt x nUser] fading macroscópico em W
            antennaList:    lista de antenas
            userThroughput: [nUser x nSlots] throughput histórico (linhas = ID do usuário)
        """
        for iAntenna in self.attachedBS.antennaList:
            iAntenna.baseStationScheduling.reset(iAntenna.nTX)

        actUsers = self.get_active_users()
        if len(actUsers) == 0:
            self.schedule_dl_common(iSlot)
            return

        # reset dos precoders (lista que será estendida, como precoder(end+1) no MATLAB)
        for iUE in self.attachedUsers:
            iUE.scheduling.DL.precoder = [{'W': 0}]

        nRBFreq = self.transmissionParameters.DL.resourceGrid.nRBFreq
        actUserIds = np.array([u.id for u in actUsers], dtype=int)
        nActUsers = len(actUsers)
        nTX = self.attachedBS.antennaList[0].nTX
        antId = self.attachedBS.antennaList[0].id  # 0-based
        macroFading = np.asarray(macroFading, dtype=float)
        nAnt = macroFading.shape[0]

        # SINR com fading macroscópico (força do canal para o agrupamento)
        macroFading = macroFading[:, actUserIds]
        signal = macroFading[antId, :]
        antennaPower = np.array([a.transmitPower for a in antennaList], dtype=float)

        interferers = np.arange(nAnt) != antId
        interference = 0
        if np.any(interferers):
            interference = np.sum(macroFading[interferers, :] * antennaPower[interferers][:, np.newaxis], axis=0)

        # ruído em todo o grid
        noise = np.asarray(NetworkElementWithPosition.get_noise_power_w(
            self.attachedUsers, self.transmissionParameters.DL.resourceGrid), dtype=float)
        if noise.size not in (1, nActUsers):
            # no MATLAB isso daria erro de dimensão; aqui usa o ruído dos usuários ativos
            attachedIdx = {id(u): k for k, u in enumerate(self.attachedUsers)}
            noise = noise[[attachedIdx[id(u)] for u in actUsers]]
        macroFadingSinr = signal / (interference + noise)

        # agrupamento a cada nConstantSlots (iSlot 1-based como no Vienna)
        executeGrouping = ((iSlot - 1) % self.nConstantSlots) == 0

        # canal [nTX x nActUsers x nRBFreq]
        channel = np.zeros((nTX, nActUsers, nRBFreq), dtype=complex)
        for iUser in range(nActUsers):
            H = np.asarray(field(_effective_channel(effectChannel, actUserIds[iUser], antId), 'H'))
            channel[:, iUser, :] = np.reshape(H[:, :, 0, :], (nTX, nRBFreq), order='F')

        # throughput médio (fairness)
        avgThroughput = np.zeros(len(self.attachedUsers))
        if userThroughput is not None and np.size(userThroughput) > 0:
            attachedIds = np.array([u.id for u in self.attachedUsers], dtype=int)
            avgThroughput = np.mean(np.asarray(userThroughput)[attachedIds, :], axis=1)

        # potência total (o ruído é para a banda inteira)
        powerConstraint = self.attachedBS.antennaList[0].transmitPower

        for iRBFreq in range(nRBFreq):
            # agrupamento
            if executeGrouping:
                localGroupedUserIds = np.asarray(self.groupingAlgorithm.execute(
                    channel[:, :, iRBFreq], powerConstraint, macroFadingSinr, avgThroughput), dtype=int)
                self.userGroups[iRBFreq] = actUserIds[localGroupedUserIds]
            else:
                # grupo do último slot, apenas usuários ativos, em índices locais
                localGroupedUserIds = np.flatnonzero(np.isin(actUserIds, self.userGroups[iRBFreq]))

            # precoders ZF normalizados
            H = channel[:, localGroupedUserIds, iRBFreq]            # [nTX x nUsers]
            HH = H.conj().T
            thisPrecoders = mldivide(HH @ H, HH)                    # [nUsers x nTX]
            rowNorm = np.linalg.norm(thisPrecoders, axis=1)
            thisPrecoders = (thisPrecoders / rowNorm[:, np.newaxis]).T  # [nTX x nUsers]

            for iAntenna in self.attachedBS.antennaList:
                prec = iAntenna.baseStationScheduling.precoder
                for iT in range(prec.shape[1]):
                    prec[iRBFreq, iT] = {'W': thisPrecoders}

            # alocação de usuários
            for k in range(len(localGroupedUserIds)):
                ue = actUsers[localGroupedUserIds[k]]
                ue.scheduling.DL.precoder = _precoder_as_list(ue.scheduling.DL.precoder) + [{'W': thisPrecoders[:, [k]]}]
                for iAntenna in self.attachedBS.antennaList:
                    iAntenna.baseStationScheduling.userAllocation[iRBFreq, :, k] = ue.id

        # número de usuários por RB (IDs 0-based: ">0" -> ">=0")
        userCount = np.sum(self.attachedBS.antennaList[0].baseStationScheduling.userAllocation >= 0, axis=2)
        for iAntenna in self.attachedBS.antennaList:
            iAntenna.baseStationScheduling.userCount = userCount.copy()

        self.schedule_dl_common(iSlot)

    def set_precoder_dl(self, assignedRBs, feedback, user):
        """Sobrescreve a superclasse: precoders zero-forcing já calculados."""
        prec = _precoder_as_list(user.scheduling.DL.precoder)
        # remove o precoder inicial
        prec = prec[1:]
        # duplica para os RBs no tempo: repmat(p, 1, nRBTime)' -> [K*nRBTime x 1]
        nRBTime = self.transmissionParameters.DL.resourceGrid.nRBTime
        tiled = prec * int(nRBTime)
        arr = np.empty((len(tiled), 1), dtype=object)
        for i, p in enumerate(tiled):
            arr[i, 0] = p
        user.scheduling.DL.precoder = arr
