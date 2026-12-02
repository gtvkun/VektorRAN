"""Equivalente a scheduler.signaling.UserScheduling (Vienna 5G SL Simulator).

Informação de escalonamento de um usuário: RBs alocados, número de codewords
e camadas, precoders, CQI e sinalização NOMA/HARQ.

Convenções do porte:
    - ``assignedRBs``: índices lineares 0-based em ordem Fortran (column-major)
      no grid [nRBFreq x nRBTime] (ver scheduler._utils).
    - ``iRBFreq``/``iRBTime``: índices 0-based.
    - ``precoder``: array numpy de objetos [nRBscheduled x nAnt] com dicts
      ``{'W': ...}``.
"""
from __future__ import annotations

import numpy as np

from .._utils import find_f


class UserScheduling:
    """Informação de escalonamento de um usuário."""

    def __init__(self):
        # nenhum RB alocado por padrão
        self.assignedRBs = np.zeros(0, dtype=int)
        self.iRBFreq = np.zeros(0, dtype=int)
        self.iRBTime = np.zeros(0, dtype=int)
        self.nRBscheduled = 0
        # [1 x nSlotsTotal] cell -> list de arrays de índices
        self.assignedRBsBuffer = []

        # padrões para "sem transmissão"
        self.nCodeword = 0
        self.CQI = np.zeros(0, dtype=int)
        self.nLayer = 1
        # [nCodewords x nTotalSlot]
        self.CQIBuffer = np.zeros((0, 0))

        # struct('W', 0)
        self.precoder = {'W': 0}

        # NOMA - sem NOMA
        self.nomaPowerShare = 1

        # HARQ
        self.harqCodewordRV = np.zeros(2)

    def set_user_scheduling(self, useHARQ):
        """Define sinalização NOMA e HARQ."""
        # reset NOMA - sem NOMA
        self.nomaPowerShare = np.ones((int(self.nLayer), 1))

        # guarda índices de RBs e CQIs se retransmissão for necessária
        if useHARQ:
            self.harq_buffer()

    def set_user_allocation(self, userAllocation, userID):
        """Lê a alocação do usuário a partir do baseStationScheduling.

        input:
            userAllocation: [nRBFreq x nRBTime x nAllowedMultiUsers] IDs de usuário por RB
            userID:         ID deste usuário
        """
        hits = np.sum(np.asarray(userAllocation) == userID, axis=2)
        self.assignedRBs = find_f(hits)
        self.iRBFreq, self.iRBTime = np.unravel_index(self.assignedRBs, hits.shape, order='F')
        self.iRBFreq = np.asarray(self.iRBFreq, dtype=int)
        self.iRBTime = np.asarray(self.iRBTime, dtype=int)
        self.nRBscheduled = int(self.assignedRBs.shape[0])

    def to_struct(self) -> dict:
        """Retorna dict com a informação elementar de escalonamento do usuário."""
        return {
            'assignedRBs': self.assignedRBs,
            'nCodeword': self.nCodeword,
            'CQI': self.CQI,
            'nLayer': self.nLayer,
            'nomaPowerShare': self.nomaPowerShare,
            'harqCodewordRV': self.harqCodewordRV,
        }

    def initiate_retransmission(self, cwAcknowledgment):
        """Incrementa a redundancy version se retransmissão for necessária.

        output:
            RV: [1 x nCodewords] redundancy version de cada codeword
        """
        ack = np.asarray(cwAcknowledgment).astype(bool)
        RV = (1 + np.asarray(self.harqCodewordRV, dtype=float)) * (~ack)
        # reseta se ultrapassar a RV máxima 3
        RV[RV > 3] = 0
        self.harqCodewordRV = RV
        return RV

    def get_user_cqi(self, feedbackDelay, iCW):
        """CQI usado na transmissão original do codeword ``iCW`` (0-based)."""
        CQIBufferLength = self.CQIBuffer.shape[1]
        # MATLAB: columnIndex = len - (delay-1) (1-based) -> 0-based: len - delay
        columnIndex = CQIBufferLength - int(feedbackDelay)
        allCodewordsCQI = self.CQIBuffer[:, columnIndex]
        return allCodewordsCQI[iCW]

    def get_user_allocation(self, feedbackDelay):
        """Índices lineares dos RBs alocados na transmissão original."""
        RBsBufferLength = len(self.assignedRBsBuffer)
        RBsIndex = RBsBufferLength - int(feedbackDelay)  # 0-based
        return self.assignedRBsBuffer[RBsIndex]

    def harq_buffer(self):
        """Guarda índices de RBs e CQIs atribuídos ao usuário em todos os slots."""
        self.assignedRBsBuffer = list(self.assignedRBsBuffer) + [self.assignedRBs]
        cqiCol = np.asarray(self.CQI, dtype=float).reshape(-1, 1)
        if self.CQIBuffer.size == 0:
            self.CQIBuffer = cqiCol
        else:
            self.CQIBuffer = np.hstack([self.CQIBuffer, cqiCol])
