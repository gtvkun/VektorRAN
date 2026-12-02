"""Equivalente a scheduler.grouping.ExhaustiveGrouping (Vienna 5G SL Simulator).

Busca exaustiva: testa todas as combinações de usuários e escolhe a que
maximiza a soma das taxas.
"""
from __future__ import annotations

import numpy as np

from .._utils import mrdivide
from .grouping import Grouping


class ExhaustiveGrouping(Grouping):
    """Agrupamento por busca exaustiva."""

    def __init__(self, schedulerGroupingParams):
        super().__init__()
        self.maxGroupSizeParam = schedulerGroupingParams.maxGroupSize

    def execute(self, channel, txPower, macroFading, *_):
        """Retorna os índices 0-based do grupo com maior soma das taxas."""
        channel = np.asarray(channel)
        macroFading = np.asarray(macroFading, dtype=float).reshape(-1)
        nTX = channel.shape[0]
        nUser = channel.shape[1]
        maxSumRate = 0

        maxGroupSize = self.get_maximum_user_group_size(nTX, nUser)
        C = self.calculate_correlation(channel, nUser)

        maxRateGroup = np.zeros(nUser, dtype=bool)
        bits = np.arange(nUser)

        # mesma ordem do contador binário do MATLAB (usuário 0 = bit menos significativo)
        for i in range(1, 2 ** nUser):
            candidateGroup = ((i >> bits) & 1).astype(bool)

            G = int(np.sum(candidateGroup))
            if G > maxGroupSize:
                continue  # grupo grande demais

            if np.max(C[np.ix_(candidateGroup, candidateGroup)]) > 0.9:
                continue  # canais correlacionados

            Hg = channel[:, candidateGroup]
            Fg = mrdivide(Hg, Hg.conj().T @ Hg)

            R = np.sum(np.log2(1 + txPower / G * macroFading[candidateGroup] / np.linalg.norm(Fg, axis=0) ** 2))

            if R > maxSumRate:
                maxSumRate = R
                maxRateGroup = candidateGroup

        return np.flatnonzero(maxRateGroup)
