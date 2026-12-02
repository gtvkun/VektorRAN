"""Equivalente a scheduler.BestCQIScheduler (Vienna 5G SL Simulator).

Escalona em cada RB o usuário com o maior CQI estimado (soma sobre
codewords). Empates são resolvidos aleatoriamente.
"""
from __future__ import annotations

import numpy as np

from ._utils import find_f
from .scheduler import Scheduler


class BestCQIScheduler(Scheduler):
    """Escalonador Best CQI."""

    def __init__(self, params, attachedBS, sinrAverager):
        super().__init__(params, attachedBS, sinrAverager, 1)

    def schedule_dl(self, currentTime, *_):
        """Define userAllocation (melhor CQI por RB) e chama schedule_dl_common."""
        nRBTime = self.transmissionParameters.DL.resourceGrid.nRBTime
        nRBFreq = self.transmissionParameters.DL.resourceGrid.nRBFreq
        nRB = nRBFreq * nRBTime

        for iAntenna in self.attachedBS.antennaList:
            iAntenna.baseStationScheduling.reset(iAntenna.nTX)

        allActiveUsers = self.get_active_users()

        if len(allActiveUsers) > 0:
            allocatedRB, harqUsers = self.update_harq_mask_dl(allActiveUsers)
            unusedRBs = np.zeros(0, dtype=int)

            nResourcesForScheduling = int(np.sum(self.attachedBS.antennaList[0].baseStationScheduling.rbGridMask))

            if nResourcesForScheduling:
                # NOTA: setdiff do MATLAB ordena; aqui mantém-se a ordem de associação
                activeUsers = [u for u in allActiveUsers if not any(u is h for h in harqUsers)]

                if len(activeUsers) > 0:
                    nUserActive = len(activeUsers)
                    maxNCW = self.transmissionParameters.DL.layerMapping.maxNCodewords

                    # [nRBFreq x nRBTime x maxNCodewords x nUserActive]
                    CQIsAttached = np.zeros((nRBFreq, nRBTime, maxNCW, nUserActive))
                    for iUser, thisUser in enumerate(activeUsers):
                        thisFeedback = thisUser.userFeedback.DL.get_data()
                        if thisFeedback.isValid:
                            _, nCodeword = self.transmissionParameters.DL.layerMapping.decide_for_n_layer(
                                thisFeedback.rankIndicator)
                            est = np.asarray(thisFeedback.estimatedCQI)
                            if est.ndim == 2:
                                est = est[:, :, np.newaxis]
                            CQIsAttached[:, :, :nCodeword, iUser] = est[:, :, :nCodeword]

                    # NOTA: sorteia um usuário entre os que têm o maior CQI
                    CQIsAttached = np.sum(CQIsAttached, axis=2)          # soma sobre codewords
                    maxCQI = np.max(CQIsAttached, axis=2)
                    # [nRB x nUserActive], linhas em ordem column-major (como reshape do MATLAB)
                    flatCQI = CQIsAttached.reshape((nRB, nUserActive), order='F')
                    maxCandidates = maxCQI.reshape(-1, order='F')[:, np.newaxis] == flatCQI

                    nCandidates = np.sum(maxCandidates, axis=1)
                    iCandidate = np.floor(nCandidates * np.random.rand(nRB)).astype(int)  # 0-based
                    # posição (0-based) do iCandidate-ésimo candidato em cada RB
                    rank = np.cumsum(maxCandidates, axis=1) - 1
                    pick = maxCandidates & (rank == iCandidate[:, np.newaxis])
                    userAllocation = np.argmax(pick, axis=1)  # índice em activeUsers, por RB (ordem F)

                    rbMask = self.attachedBS.antennaList[0].baseStationScheduling.rbGridMask
                    idxMask = find_f(rbMask)
                    activeIDs = np.array([u.id for u in activeUsers], dtype=int)
                    values = activeIDs[userAllocation[idxMask]]
                    for iAntenna in self.attachedBS.antennaList:
                        ua = iAntenna.baseStationScheduling.userAllocation
                        ua[np.unravel_index(idxMask, ua.shape, order='F')] = values
                else:
                    unusedRBs = find_f(self.attachedBS.antennaList[0].baseStationScheduling.userAllocation != -1)

            self.reset_harq_mask_dl(allocatedRB, unusedRBs)

        # NOMA
        self.nomaScheduler.schedule_noma(self.attachedBS)

        # cálculos comuns
        self.schedule_dl_common(currentTime)
