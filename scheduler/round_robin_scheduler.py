"""Equivalente a scheduler.RoundRobinScheduler (Vienna 5G SL Simulator).

Escalona os usuários na ordem de associação. Se os usuários têm peso de
escalonamento (``schedulingWeight``), mais de um recurso lhes é alocado
quando escalonados (weighted Round Robin).

Convenção: ``nonHarqLastScheduledDL`` é a posição **0-based** do último
usuário (sem HARQ) escalonado em ``attachedUsers``; ``-1`` = nenhum (no
MATLAB: posição 1-based, 0 = nenhum). Por isso o deslocamento circular é
``nonHarqLastScheduledDL + 1``.
"""
from __future__ import annotations

import numpy as np

from ._utils import find_f, mask_set
from .scheduler import Scheduler


class RoundRobinScheduler(Scheduler):
    """Escalonador Round Robin (ponderado)."""

    def __init__(self, params, attachedBS, sinrAverager):
        # só um usuário por RB
        maxUserGroupSize = 1
        super().__init__(params, attachedBS, sinrAverager, maxUserGroupSize)
        # número de recursos não escalonados do último usuário escalonado
        self.unscheduledResourcesDL = 0
        # posição 0-based do último usuário escalonado (-1 = nenhum)
        self.nonHarqLastScheduledDL = -1

    def schedule_dl(self, currentTime, *_):
        """Atribui RBs conforme a posição na fila e o modelo de tráfego."""
        for iAntenna in self.attachedBS.antennaList:
            iAntenna.baseStationScheduling.reset(iAntenna.nTX)

        allActiveUsers = self.get_active_users()

        lastScheduled = -1
        nUnused = 0

        if len(allActiveUsers) > 0:
            # retransmissões HARQ usam os mesmos RBs do slot anterior
            allocatedRB, harqUsers = self.update_harq_mask_dl(allActiveUsers)

            unusedRBs = np.zeros(0, dtype=int)

            rbGridMask0 = self.attachedBS.antennaList[0].baseStationScheduling.rbGridMask
            nResourcesForScheduling = int(np.sum(rbGridMask0))

            if nResourcesForScheduling:
                # usuários ativos que não precisam de retransmissão
                # NOTA: setdiff do MATLAB ordena; aqui mantém-se a ordem de associação
                activeUsers = [u for u in allActiveUsers if not any(u is h for h in harqUsers)]

                if len(activeUsers) > 0:
                    activeUsersID = np.array([u.id for u in activeUsers], dtype=int)
                    activeUsersWeights = np.array([u.schedulingWeight for u in activeUsers], dtype=int)

                    # termina de escalonar o último usuário do slot anterior
                    headSeg = np.zeros(0, dtype=int)
                    if self.unscheduledResourcesDL > 0:
                        headSeg = np.repeat(self.attachedUsers[self.nonHarqLastScheduledDL].id,
                                            min(self.unscheduledResourcesDL, nResourcesForScheduling))

                    # ordem de escalonamento dos próximos usuários na fila
                    shift = self.nonHarqLastScheduledDL + 1  # == posição 1-based do MATLAB
                    nResourcesForSchedulingLeft = nResourcesForScheduling - len(headSeg)
                    schedulingSeq = np.repeat(np.roll(activeUsersID, -shift), np.roll(activeUsersWeights, -shift))
                    middleSeg = np.tile(schedulingSeq, nResourcesForSchedulingLeft // len(schedulingSeq))

                    # segmento final e concatenação
                    tailSeg = schedulingSeq[:nResourcesForSchedulingLeft % len(schedulingSeq)]
                    scheduledUsers = np.concatenate([headSeg, middleSeg, tailSeg]).astype(int)

                    # alocação (preenchimento column-major como no MATLAB)
                    for iAntenna in self.attachedBS.antennaList:
                        mask_set(iAntenna.baseStationScheduling.userAllocation,
                                 iAntenna.baseStationScheduling.rbGridMask, scheduledUsers)

                    # posição do último usuário escalonado
                    lastActiveID = scheduledUsers[-1]
                    attachedIDs = np.array([u.id for u in self.attachedUsers], dtype=int)
                    lastScheduled = int(np.flatnonzero(attachedIDs == lastActiveID)[0])

                    # recursos que faltaram ao último usuário escalonado
                    if len(tailSeg) == 0:
                        if len(headSeg) == nResourcesForScheduling:
                            nUnused = self.unscheduledResourcesDL - nResourcesForScheduling
                    else:
                        nUnused = self.attachedUsers[lastScheduled].schedulingWeight - int(np.sum(tailSeg == lastActiveID))
                else:
                    # só há usuários com retransmissão
                    unusedRBs = find_f(self.attachedBS.antennaList[0].baseStationScheduling.userAllocation != -1)

            self.reset_harq_mask_dl(allocatedRB, unusedRBs)

        # informação para o próximo slot
        self.nonHarqLastScheduledDL = lastScheduled
        self.unscheduledResourcesDL = nUnused

        # NOMA
        self.nomaScheduler.schedule_noma(self.attachedBS)

        # cálculos comuns
        self.schedule_dl_common(currentTime)

    def update_attached_users(self, newUserList):
        """Atualiza attachedUsers e nonHarqLastScheduledDL preservando a rodada."""
        newUserList = list(newUserList) if newUserList is not None else []
        if len(newUserList) > 0:
            # NOTA: fiel ao Vienna - compara a posição do último escalonado com
            # os IDs da nova lista (com posição e IDs 0-based o resultado é o mesmo)
            ids = np.array([u.id for u in newUserList])
            hits = np.flatnonzero(self.nonHarqLastScheduledDL == ids)
            newPosition = int(hits[0]) if hits.size else -1
        else:
            newPosition = -1
            self.unscheduledResourcesDL = 0

        if newPosition >= 0:
            self.nonHarqLastScheduledDL = newPosition
        else:
            # último usuário escalonado não está mais associado
            self.nonHarqLastScheduledDL = -1
            self.unscheduledResourcesDL = 0

        self.attachedUsers = newUserList
