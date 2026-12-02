"""Equivalente a simulation.ChunkConfig (Vienna 5G SL Simulator)."""
from __future__ import annotations

from typing import Any, Optional

import numpy as np


class ChunkConfig:
    """Container com a configuração específica de um chunk.

    O SimulationSetup cria um ChunkConfig para cada ChunkSimulation. Todas as
    informações necessárias para simular um chunk devem estar aqui, para que
    o ChunkSimulation possa rodar de forma independente.
    """

    def __init__(self) -> None:
        # cópia dos parâmetros da simulação (parameters.Parameters)
        self.params: Any = None
        # identificador do chunk (0-based)
        self.chunkId: Optional[int] = None
        # [nBS] lista de estações base deste chunk
        self.baseStationList: list = []
        # [nUser] lista de usuários deste chunk
        self.userList: list = []
        # tools.AntennaBsMapper
        self.antennaBsMapper: Any = None
        # [nBuilding] lista de prédios (blockages.Building)
        self.buildingList: list = []
        # [nWalls] lista de paredes individuais (blockages.WallBlockage)
        # NOTE: não contém as paredes dos prédios de buildingList.
        self.wallBlockageList: list = []
        # lista de sistemas de ruas (blockages.StreetSystem)
        self.streetSystemList: list = []
        # [nSlots] bool: True se o slot é o primeiro de um novo segmento
        self.isNewSegment: Optional[np.ndarray] = None
        # linkQualityModel.InterNumerologyInterference
        self.iniFactors: Any = None

    @property
    def nBuilding(self) -> int:
        """Número de prédios neste chunk."""
        return len(self.buildingList) if self.buildingList is not None else 0

    @property
    def nWallBlockages(self) -> int:
        """Número de paredes (wall blockages) neste chunk."""
        return len(self.wallBlockageList) if self.wallBlockageList is not None else 0
