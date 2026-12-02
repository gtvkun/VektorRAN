"""Equivalente a blockages.Blockage (Vienna 5G SL Simulator).

Superclasse de todos os elementos de bloqueio.
"""
from abc import ABC, abstractmethod

from tools.hidden_handle import HiddenHandle


class Blockage(HiddenHandle, ABC):
    """Superclasse para bloqueios (centro x, y e raio r no plano xy)."""

    def __init__(self, x=0.0, y=0.0, r=1.0):
        # centro e raio do círculo que envolve o bloqueio (plano xy)
        self.r = r
        self.x = x
        self.y = y

    @abstractmethod
    def check_blockage(self, userPositionsList, antennaPositionsList):
        """Retorna array lógico de enlaces LOS bloqueados."""

    @staticmethod
    def get_ordered_wall_list(buildingsList, wallBlockageList):
        """Lista de todas as paredes na "ordem global".

        1. paredes dos prédios; 2. paredes avulsas (WallBlockage).
        """
        wallList = []
        for building in (buildingsList or []):
            wallList.extend(building.wallList)
        if wallBlockageList is not None and len(wallBlockageList) > 0:
            wallList.extend(list(wallBlockageList))
        return wallList

    @staticmethod
    def get_default_scalar_element():
        """Elemento padrão para arrays heterogêneos (WallBlockage)."""
        from .wall_blockage import WallBlockage
        return WallBlockage()
