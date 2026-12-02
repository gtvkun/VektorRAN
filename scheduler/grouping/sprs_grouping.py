"""Equivalente a scheduler.grouping.SprsGrouping (Vienna 5G SL Simulator).

SPRS - Single Path Random Sampling: começa pelo usuário de maior prioridade
e adiciona o próximo usuário a partir de um conjunto aleatório de candidatos,
maximizando a taxa e considerando fairness (parâmetros a e b):
    Max throughput: a=1, b=0; Proportional fair: a=1, b=1; Max-min: a=0, b=1.
"""
from __future__ import annotations

import numpy as np

from .._utils import mrdivide, nanargmax
from .grouping import Grouping


class SprsGrouping(Grouping):
    """Agrupamento SPRS."""

    def __init__(self, schedulerGroupingParams, resourceGrid):
        super().__init__()
        self.maxCorrelationParam = schedulerGroupingParams.sprsMaxCorrelation
        self.maxGroupSizeParam = schedulerGroupingParams.maxGroupSize
        self.skipProbability = schedulerGroupingParams.sprsSkipProbability
        self.aFairnessParam = schedulerGroupingParams.spsrFactorA
        self.bFairnessParam = schedulerGroupingParams.sprsFactorB
        self.timeBandwithProduct = resourceGrid.sizeRbFreqHz * resourceGrid.sizeRbTimeS

    def execute(self, H, Ptotal, macro, avgThroughput, *_):
        """Retorna os índices 0-based dos usuários agrupados."""
        H = np.asarray(H)
        macro = np.asarray(macro, dtype=float).reshape(-1)
        avgThroughput = np.asarray(avgThroughput, dtype=float).reshape(-1)
        a = self.aFairnessParam
        b = self.bFairnessParam

        nGroupedUser = 1
        nTX = H.shape[0]
        nUser = H.shape[1]
        sample_size = (1 - self.skipProbability) * nUser

        maxGroupSize = self.get_maximum_user_group_size(nTX, nUser)
        C = self.calculate_correlation(H, nUser)

        with np.errstate(divide='ignore', invalid='ignore'):
            # usuário inicial
            # NOTA: avgThroughput tem nAttached elementos (fiel ao Vienna); usa os
            # primeiros nUser para casar com o broadcasting do MATLAB quando iguais
            priority = np.log2(1 + Ptotal * macro * np.linalg.norm(H, axis=0) ** 2) ** a / avgThroughput[:nUser] ** b
            first = nanargmax(priority)
            group = [first]
            R_current = np.log2(1 + Ptotal * macro[first] * np.linalg.norm(H[:, first]) ** 2)
            pool = np.array([k for k in range(nUser) if k != first], dtype=int)

            while pool.size > 0 and nGroupedUser < maxGroupSize:
                # remove usuários fortemente correlacionados
                is_correlated = np.sum(C[:, group] > self.maxCorrelationParam, axis=1).astype(bool)
                is_correlated = is_correlated[pool]
                pool = pool[~is_correlated]
                if pool.size == 0:
                    break

                # amostragem do pool de candidatos
                p = max(1 - sample_size / len(pool), 0)
                local_pool = pool[np.random.rand(len(pool)) > p]
                nCandidate = len(local_pool)

                priority = np.zeros(nCandidate)
                R = np.zeros(nCandidate)

                if local_pool.size == 0:
                    break

                for k in range(nCandidate):
                    testGroup = group + [int(local_pool[k])]
                    Hg = H[:, testGroup]
                    Fg = mrdivide(Hg, Hg.conj().T @ Hg)
                    nGroupedUser = len(group) + 1
                    Fg = Fg[:, :nGroupedUser]  # descarta canais do espaço nulo
                    Rg = np.log2(1 + Ptotal / nGroupedUser * macro[testGroup] / np.linalg.norm(Fg, axis=0) ** 2)
                    R[k] = np.sum(Rg)
                    Rg = self.timeBandwithProduct * Rg ** a / avgThroughput[testGroup] ** b
                    priority[k] = np.sum(Rg)

                R_new_index = nanargmax(priority)
                newUserId = int(local_pool[R_new_index])
                R_new = R[R_new_index]

                if R_new > R_current:
                    R_current = R_new
                    group.append(newUserId)
                    pool = pool[pool != newUserId]
                else:
                    break

        return np.array(group, dtype=int)
