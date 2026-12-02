"""Equivalente a blockages.WallBlockage (Vienna 5G SL Simulator).

Parede planar (polígono 3D com pelo menos 3 cantos) com perda de
penetração. Usada isoladamente ou para compor prédios.
"""
import numpy as np
from scipy.linalg import orth

from .blockage import Blockage


def _get(obj, name):
    if isinstance(obj, dict):
        return obj[name]
    return getattr(obj, name)


class WallBlockage(Blockage):
    """Parede de bloqueio."""

    def __init__(self, cornerList=None, loss=None):
        if cornerList is None:
            cornerList = [[1, 0, 0, 1, 1], [0, 0, 1, 1, 0], [0, 0, 1, 1, 0]]
            loss = 10
        cornerList = np.asarray(cornerList, dtype=float)
        nCorners = cornerList.shape[1]
        if nCorners < 3:
            raise ValueError('use at least three points to specify a wall')
        if cornerList.shape[0] < 3:
            raise ValueError('use 3D points for corners')

        xSize = np.max(cornerList[0, :]) - np.min(cornerList[0, :])
        ySize = np.max(cornerList[1, :]) - np.min(cornerList[1, :])
        xCenter = np.min(cornerList[0, :]) + xSize / 2
        yCenter = np.min(cornerList[1, :]) + ySize / 2
        r = 0.5 * np.sqrt(xSize ** 2 + ySize ** 2)
        super().__init__(xCenter, yCenter, r)

        # vetores a partir do primeiro canto
        vectors = cornerList[:, [0]] - cornerList[:, 1:]
        basis = orth(vectors)
        # NOTA: o sinal do vetor normal pode diferir do MATLAB (SVD); os
        # resultados de checkBlockage/checkIsInside não dependem do sinal.
        normVector = np.cross(basis[:, 0], basis[:, 1])
        self.normVec = normVector / np.linalg.norm(normVector, 2)  # [3,]
        self.normDist = float(self.normVec @ cornerList[:, 0])
        self.cornerList = cornerList
        self.loss = loss

    def check_is_inside(self, ue):
        """True se o ponto (projetado no plano) estiver dentro da parede."""
        return self._get_winding_number(np.asarray(ue, dtype=float)) > 0.1

    def check_blockage(self, ue, ant):
        """Verifica se esta parede bloqueia os caminhos LOS ue[:,i] <-> ant[:,i].

        ue, ant: [3 x n]. Retorna [n] bool (True -> colisão).
        """
        ue = np.asarray(ue, dtype=float)
        ant = np.asarray(ant, dtype=float)
        vec = ue - ant
        # projeta o usuário no plano da parede
        with np.errstate(divide='ignore', invalid='ignore'):
            factor = (self.normDist - self.normVec @ ue) / (self.normVec @ vec)
            projUe = ue + vec * factor[None, :]

        # (debug plot do original omitido)
        return self._get_winding_number(projUe) > 0.1

    def plot_wall(self, color, transparency, ax=None):
        """Desenha a parede (fill3). Usa eixo 3D se disponível."""
        import matplotlib.pyplot as plt
        if ax is None:
            ax = plt.gca()
        c = self.cornerList
        c1 = np.hstack((c, c[:, [0]]))
        if getattr(ax, 'name', '') == '3d':
            from mpl_toolkits.mplot3d.art3d import Poly3DCollection
            poly = Poly3DCollection([list(zip(c1[0, :], c1[1, :], c1[2, :]))],
                                    facecolors=[color], alpha=transparency)
            ax.add_collection3d(poly)
            return poly
        return ax.fill(c1[0, :], c1[1, :], color=color, alpha=transparency)[0]

    def plot_floor_plan_edge(self, color, ax=None):
        """Desenha a aresta da planta baixa (entre os dois primeiros cantos)."""
        import matplotlib.pyplot as plt
        if ax is None:
            ax = plt.gca()
        c = self.cornerList
        if getattr(ax, 'name', '') == '3d':
            return ax.plot([c[0, 0], c[0, 1]], [c[1, 0], c[1, 1]], [0, 0], color=color)
        return ax.plot([c[0, 0], c[0, 1]], [c[1, 0], c[1, 1]], color=color)

    def _get_winding_number(self, point):
        """Número de voltas (point-in-polygon) para pontos [3 x n].

        Soma dos ângulos entre vetores consecutivos ponto->canto; ~2*pi
        dentro, ~0 fora. Pontos sobre cantos recebem 1.
        """
        polygon = self.cornerList
        nPoints = point.shape[1]

        # vec: [3 x nPoints x nCorners]
        vec = polygon[:, None, :] - point[:, :, None]
        lenVec = np.linalg.norm(vec, axis=0, keepdims=True)
        invalid = lenVec < 1e-10

        with np.errstate(divide='ignore', invalid='ignore'):
            vec = vec / lenVec
            shiftvec = np.roll(vec, 1, axis=2)
            dotvec = np.sum(shiftvec * vec, axis=0)
            crossvec = np.cross(shiftvec, vec, axis=0)
            diffAngle = np.arctan2(np.einsum('i,ijk->jk', self.normVec, crossvec), dotvec)
            windingNum = np.abs(np.sum(diffAngle, axis=1))  # [nPoints]

        windingNum[np.any(invalid[0], axis=1)] = 1
        return windingNum.reshape(nPoints)

    @staticmethod
    def generate_predefined_positions(wallParameter, *_):
        """Cria cópias da parede (cornerList) em cada posição predefinida."""
        positions = np.asarray(_get(wallParameter, 'positions'), dtype=float)
        cornerList = np.asarray(_get(wallParameter, 'cornerList'), dtype=float)
        loss = _get(wallParameter, 'loss')
        nWalls = positions.shape[1]

        newWallBlockages = []
        for iWall in range(nWalls):
            newWallBlockages.append(WallBlockage(positions[:, [iWall]] + cornerList, loss))
        return newWallBlockages
