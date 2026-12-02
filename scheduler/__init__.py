"""Equivalente ao pacote scheduler (Vienna 5G SL Simulator).

O escalonador aloca resource blocks aos usuários de cada estação base e
define potência, precoder, CQI e número de codewords/camadas.

Arquivos:
    Scheduler           - superclasse abstrata
    RoundRobinScheduler - Round Robin (ponderado)
    BestCQIScheduler    - melhor CQI por RB
    QoSAwareScheduler   - ciente de QoS (latência/confiabilidade/fairness)
    MultiUserScheduler  - MU-MIMO com agrupamento de usuários e ZF
    NomaScheduler       - escalonamento NOMA/MUST

Subpacotes: grouping, signaling, spectrum_scheduler.

Convenções (ver scheduler._utils): IDs 0-based com sentinela -1; índices
lineares de RB 0-based em ordem Fortran (column-major).
"""
from .scheduler import Scheduler
from .noma_scheduler import NomaScheduler
from .round_robin_scheduler import RoundRobinScheduler
from .best_cqi_scheduler import BestCQIScheduler
from .multi_user_scheduler import MultiUserScheduler
from .qos_aware_scheduler import QoSAwareScheduler

__all__ = ['Scheduler', 'NomaScheduler', 'RoundRobinScheduler', 'BestCQIScheduler',
           'MultiUserScheduler', 'QoSAwareScheduler']
