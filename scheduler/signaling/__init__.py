"""Equivalente ao pacote scheduler.signaling (Vienna 5G SL Simulator).

Sinalização do escalonador para estações base e usuários.

Arquivos:
    BaseStationScheduling - informação de escalonamento de uma estação base
    UserScheduling        - informação de escalonamento de um usuário
"""
from .base_station_scheduling import BaseStationScheduling
from .user_scheduling import UserScheduling

__all__ = ['BaseStationScheduling', 'UserScheduling']
