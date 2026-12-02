"""Equivalente a blockages.Building (Vienna 5G SL Simulator).

Prédio com planta arbitrária e altura; composto por WallBlockage
(paredes laterais + teto).
"""
import numpy as np

from .blockage import Blockage
from .wall_blockage import WallBlockage


def _get(obj, name):
    if isinstance(obj, dict):
        return obj[name]
    return getattr(obj, name)


class Building(Blockage):
    """Prédio com planta arbitrária."""

    def __init__(self, floorPlan=None, height=None, loss=None, name=""):
        if floorPlan is None:
            floorPlan = [[1, 0, 0, 1, 1], [0, 0, 1, 1, 0]]
            height = 5
            loss = 3
            name = ""
        floorPlan = np.asarray(floorPlan, dtype=float)

        xSize = np.max(floorPlan[0, :]) - np.min(floorPlan[0, :])
        ySize = np.max(floorPlan[1, :]) - np.min(floorPlan[1, :])
        xCenter = np.min(floorPlan[0, :]) + xSize / 2
        yCenter = np.min(floorPlan[1, :]) + ySize / 2
        r = 0.5 * np.sqrt(ySize ** 2 + xSize ** 2)
        super().__init__(xCenter, yCenter, r)

        self.floorPlan = floorPlan
        self.ySize = ySize
        self.xSize = xSize
        self.height = height
        self.name = name

        # gera paredes
        self.wallList = []
        nCorners = floorPlan.shape[1]
        for iCorner in range(nCorners - 1):
            lowerLeft = np.append(floorPlan[:, iCorner], 0)
            lowerRight = np.append(floorPlan[:, iCorner + 1], 0)
            upperLeft = np.append(floorPlan[:, iCorner], height)
            upperRight = np.append(floorPlan[:, iCorner + 1], height)
            self.wallList.append(WallBlockage(np.column_stack((lowerLeft, lowerRight, upperRight, upperLeft)), loss))

        # teto se houver pelo menos 3 cantos
        if nCorners >= 3:
            zCeiling = height * np.ones(nCorners)
            ceiling = np.vstack((self.floorPlan, zCeiling))
            self.wallList.append(WallBlockage(ceiling, loss))

    @property
    def nWall(self):
        """Número de paredes do prédio."""
        return len(self.wallList)

    def check_blockage(self, userPositionList, antennaPositionList):
        """Bloqueio LOS ao nível do prédio (qualquer parede bloqueia)."""
        userPositionList = np.asarray(userPositionList, dtype=float)
        antennaPositionList = np.asarray(antennaPositionList, dtype=float)
        # NOTA: no MATLAB inicializa com zeros(1, nUser*nAnt), mas as paredes
        # retornam um valor por coluna (pares ue/ant) -> só funcionava com
        # n == 1. Aqui acumula com o tamanho retornado pelas paredes.
        blockageDecision = np.zeros(userPositionList.shape[1])
        for wall in self.wallList:
            blockageDecision = blockageDecision + wall.check_blockage(userPositionList, antennaPositionList)
        return blockageDecision > 0

    def check_is_inside(self, userPositionList):
        """True se o usuário estiver dentro do prédio ([2 ou 3 x nUser])."""
        userPositionList = np.array(userPositionList, dtype=float)  # cópia (semântica de valor)
        nUser = userPositionList.shape[1]
        if userPositionList.shape[0] == 2:
            # NOTA: MATLAB usa true(size(.,2)) (matriz nxn por engano); aqui vetor [n]
            isIndoorDecision = np.ones(nUser, dtype=bool)
            userPositionList = np.vstack((userPositionList, np.zeros(nUser)))
        elif userPositionList.shape[0] == 3:
            isIndoorDecision = userPositionList[2, :] < self.height
            userPositionList[2, :] = np.ones(nUser) * self.height
        else:
            raise ValueError('userPositionList is must be of dimension 3 x nUser.')

        # teto é o último elemento da lista de paredes
        ceiling = self.wallList[-1]
        return isIndoorDecision & ceiling.check_is_inside(userPositionList)

    def plot(self, color, transparency, ax=None):
        """Desenha todas as paredes do prédio."""
        for wall in self.wallList:
            wall.plot_wall(color, transparency, ax=ax)

    def plot_floor_plan(self, color, ax=None):
        """Desenha a planta baixa em 3D (z = 0)."""
        import matplotlib.pyplot as plt
        if ax is None:
            ax = plt.gca()
        if getattr(ax, 'name', '') == '3d':
            return ax.plot(self.floorPlan[0, :], self.floorPlan[1, :], np.zeros(self.floorPlan.shape[1]), color=color)
        return ax.plot(self.floorPlan[0, :], self.floorPlan[1, :], color=color)

    def plot_floor_plan_2d(self, color, ax=None):
        """Desenha a planta baixa em 2D."""
        import matplotlib.pyplot as plt
        if ax is None:
            ax = plt.gca()
        return ax.plot(self.floorPlan[0, :], self.floorPlan[1, :], color=color)

    @staticmethod
    def generate_predefined_positions(buildingParameters, *_):
        """Cria prédios (parameters.blockages.PredefinedBuilding) nas posições dadas."""
        positions = np.asarray(_get(buildingParameters, 'positions'), dtype=float)
        floorPlan = np.asarray(_get(buildingParameters, 'floorPlan'), dtype=float)
        height = _get(buildingParameters, 'height')
        loss = _get(buildingParameters, 'loss')
        nBuildings = positions.shape[1]

        buildingList = []
        for bb in range(nBuildings):
            buildingList.append(Building(positions[:, [bb]] + floorPlan, height, loss))
        return buildingList
