"""Equivalente a scheduler.grouping.SusGrouping (Vienna 5G SL Simulator).

Semi-orthogonal user selection (SUS), conforme T. Yoo e A. Goldsmith, "On
the optimality of multiantenna broadcast scheduling using zero-forcing
beamforming", IEEE JSAC, vol. 24, no. 3, 2006.
"""
from __future__ import annotations

import numpy as np

from .grouping import Grouping


class SusGrouping(Grouping):
    """Agrupamento SUS."""

    def __init__(self, schedulerGroupingParams):
        super().__init__()
        # fator de similaridade
        self.alpha = schedulerGroupingParams.susAlpha
        self.maxGroupSizeParam = schedulerGroupingParams.maxGroupSize

    def execute(self, channel, _txPower, macroFading, *_):
        """Retorna os índices 0-based dos usuários agrupados."""
        channel = np.asarray(channel)
        macroFading = np.asarray(macroFading, dtype=float).reshape(-1)
        nTX = channel.shape[0]
        nUser = channel.shape[1]
        group = -1 * np.ones(nTX, dtype=int)   # -1 = vazio (MATLAB usa 0)
        userPool = np.arange(nUser)
        nGroupedUser = 0
        projectedChannel = np.zeros((nTX, nTX), dtype=complex)  # base ortonormal dos escolhidos
        testChannel = np.zeros((nTX, nUser), dtype=complex)

        maxGroupSize = self.get_maximum_user_group_size(nTX, nUser)

        # aplica o canal macro
        H = channel * macroFading[np.newaxis, :]

        while userPool.size > 0:
            # passo 1: projeta os canais candidatos na base (usa .' sem conjugar, como no Vienna)
            P = projectedChannel[:, :nGroupedUser]
            coeff = H[:, userPool].T @ P                        # [nCand x g]
            testChannel[:, userPool] = H[:, userPool] - P @ coeff.T

            # passo 2: escolhe o de maior norma projetada
            nextLocal = int(np.argmax(np.linalg.norm(testChannel[:, userPool], axis=0)))
            nextUserId = int(userPool[nextLocal])
            nGroupedUser += 1
            group[nGroupedUser - 1] = nextUserId
            userPool = userPool[userPool != nextUserId]

            if nGroupedUser >= maxGroupSize:
                break

            # normaliza para a base ortonormal
            projectedChannel[:, nGroupedUser - 1] = testChannel[:, nextUserId] / np.linalg.norm(testChannel[:, nextUserId])

            # passo 3: remove usuários com canais correlacionados
            Hp = H[:, userPool]
            similarity = np.abs(Hp.conj().T @ projectedChannel[:, :nGroupedUser]) / np.linalg.norm(Hp, axis=0)[:, np.newaxis]
            userPool = userPool[np.sum(similarity >= self.alpha, axis=1) == 0]

        return group[group != -1]
