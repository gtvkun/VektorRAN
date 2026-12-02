"""Equivalente ao pacote scheduler.spectrumScheduler (Vienna 5G SL Simulator).

O spectrum scheduler distribui os recursos do resource grid entre as sub-BSs
e só é útil com composite base stations.

Arquivos:
    DynamicTraffic - spectrum scheduling dinâmico pelo tráfego por tecnologia
    DynamicUser    - spectrum scheduling dinâmico pelo número de usuários por tecnologia
    Static         - spectrum scheduling estático por pesos
    None_          - sem spectrum scheduling dinâmico (``None`` no Vienna)
    Super          - superclasse dos spectrum schedulers
"""
from .super import Super
from .none import None_
from .static import Static
from .dynamic_user import DynamicUser
from .dynamic_traffic import DynamicTraffic

__all__ = ['Super', 'None_', 'Static', 'DynamicUser', 'DynamicTraffic']
