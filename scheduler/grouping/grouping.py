"""Equivalente a scheduler.grouping.Grouping (Vienna 5G SL Simulator).

Classe abstrata dos algoritmos de agrupamento de usuários (MU-MIMO). Os
algoritmos implementam ``execute``, que devolve os índices (0-based) dos
usuários agrupados.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from parameters.setting.scheduler_user_grouping import SchedulerUserGrouping


class Grouping(ABC):
    """Superclasse dos algoritmos de agrupamento."""

    def __init__(self):
        # tamanho máximo do grupo (0 = ilimitado)
        self.maxGroupSizeParam = 0

    @abstractmethod
    def execute(self, channel, txPower, macroFading, avgThroughput=None, *args):
        """Executa o agrupamento.

        input:
            channel:       [nTX x nUsers] canal small-scale
            txPower:       potência disponível
            macroFading:   [nUsers] fator de fading macroscópico
            avgThroughput: [nUsers] throughput médio

        output:
            group: índices 0-based dos usuários no grupo
        """

    def get_maximum_user_group_size(self, nTX, nUser):
        """Número máximo de usuários agrupáveis (considera nTX e nUser)."""
        maxGroupSize = self.maxGroupSizeParam
        if not maxGroupSize:
            maxGroupSize = min(nTX, nUser)
        return min(nTX, nUser, maxGroupSize)

    @staticmethod
    def generate_grouping(schedulerParams, resourceGrid):
        """Cria o algoritmo de agrupamento conforme os parâmetros."""
        from .sus_grouping import SusGrouping
        from .sprs_grouping import SprsGrouping
        from .exhaustive_grouping import ExhaustiveGrouping

        ug = schedulerParams.groupingParameters.userGrouping
        if ug == SchedulerUserGrouping.SUS:
            return SusGrouping(schedulerParams.groupingParameters)
        elif ug == SchedulerUserGrouping.SPRS:
            return SprsGrouping(schedulerParams.groupingParameters, resourceGrid)
        elif ug == SchedulerUserGrouping.EXHAUSTIVE:
            return ExhaustiveGrouping(schedulerParams.groupingParameters)
        # MATLAB: switch sem otherwise -> variável indefinida (erro)
        raise ValueError('Unknown SchedulerUserGrouping.')

    @staticmethod
    def calculate_correlation(H, nUser):
        """Correlação entre canais de usuários.

        output:
            C: [nUser x nUser] |correlação| com diagonal zerada
        """
        C = H / np.linalg.norm(H, axis=0)
        C = np.abs(C.conj().T @ C)
        C = C - C * np.eye(nUser)
        return C
