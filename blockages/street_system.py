"""Equivalente a blockages.StreetSystem (Vienna 5G SL Simulator).

Sistema de ruas definido por nós (posições), matriz de conexão e labels.
Dois nós conectados formam uma rua com largura dada.

NOTA 0-based: ``labels`` são índices 0-based em colunas de ``nodeLocations``.
"""
from types import SimpleNamespace

import numpy as np

from tools.draw_circle_2d import draw_circle_2d
from tools.hidden_handle import HiddenHandle


class StreetSystem(HiddenHandle):
    """Sistema de ruas."""

    def __init__(self, nodeLocations, connectionMatrix, labels, streetWidth):
        self.nodeLocations = np.asarray(nodeLocations, dtype=float)
        self.connectionMatrix = np.asarray(connectionMatrix)
        self.labels = np.asarray(labels, dtype=int).ravel()  # 0-based
        self.streetWidth = streetWidth

        self.nStreets = int(np.sum(self.connectionMatrix))
        self.nStreetNodes = self.connectionMatrix.shape[0]

        # privado: lista de "caixas" de rua
        self._streetBoxes = []

        w = self.streetWidth
        x = self.nodeLocations[0, :]
        y = self.nodeLocations[1, :]

        # cria áreas das ruas (triângulo inferior incl. diagonal: jj <= ii)
        for ii in range(self.nStreetNodes):
            for jj in range(ii + 1):
                if self.connectionMatrix[ii, jj] > 0:
                    p1 = np.array([x[self.labels[jj]], y[self.labels[jj]]])
                    p2 = np.array([x[self.labels[ii]], y[self.labels[ii]]])

                    length = np.linalg.norm(p2 - p1, 2)
                    forwardVec = (p2 - p1) / length
                    rightVec = np.array([forwardVec[1], -forwardVec[0]])  # rotacionado para a "direita"

                    plotCoordinates = np.column_stack((
                        p1 + rightVec * w / 2,
                        p1 + forwardVec * length + rightVec * w / 2,
                        p1 + forwardVec * length - rightVec * w / 2,
                        p1 - rightVec * w / 2,
                    ))
                    self._streetBoxes.append(SimpleNamespace(
                        forwardVec=forwardVec, rightVec=rightVec, length=length,
                        plotCoordinates=plotCoordinates, p1=p1, p2=p2))

        self.totalArea = float(sum(box.length * self.streetWidth for box in self._streetBoxes))

    @property
    def streetBoxes(self):
        return self._streetBoxes

    def copy_private(self, old):
        """Copia streetBoxes de outro StreetSystem."""
        self._streetBoxes = old._streetBoxes

    def get_random_positions_2d(self, nPositions, regionOfInterest):
        """Retorna (nUser, randomPositions [2 x nUser]) aleatórias sobre as ruas."""
        randomPositions = np.zeros((2, nPositions))

        nBoxes = len(self._streetBoxes)
        boxNumbers = np.random.randint(0, nBoxes, size=nPositions)  # 0-based
        randVectors = np.random.rand(2, nPositions)

        for ii in range(nPositions):
            box = self._streetBoxes[boxNumbers[ii]]
            randomPositions[:, ii] = (box.p1
                                      + randVectors[0, ii] * box.forwardVec * box.length
                                      + (randVectors[1, ii] - 0.5) * box.rightVec * self.streetWidth)

        # remove usuários fora da ROI (exceto Interference.regionIndependentUser == 2)
        # NOTA: no MATLAB acessa placementRegion.interference; aqui usa getattr
        # com fallback para regionOfInterest.interference.
        placementRegion = regionOfInterest.placementRegion
        interference = getattr(placementRegion, 'interference', getattr(regionOfInterest, 'interference', None))
        if interference is None or int(interference) != 2:
            mask = ((randomPositions[0, :] < regionOfInterest.xMin)
                    | (randomPositions[0, :] > regionOfInterest.xMax)
                    | (randomPositions[1, :] < regionOfInterest.yMin)
                    | (randomPositions[1, :] > regionOfInterest.yMax))
            randomPositions = randomPositions[:, ~mask]

        nUser = randomPositions.shape[1]
        return nUser, randomPositions

    def plot(self, ax=None):
        """Desenha todo o sistema de ruas."""
        import matplotlib.pyplot as plt
        if ax is not None:
            plt.sca(ax)
        grey = (0.8, 0.8, 0.8)
        for box in self._streetBoxes:
            plt.fill(box.plotCoordinates[0, :], box.plotCoordinates[1, :], color=grey, linestyle='None', linewidth=0)
            draw_circle_2d(box.p1, self.streetWidth / 2, fill=True, facecolor=grey, edgecolor='none')
            draw_circle_2d(box.p2, self.streetWidth / 2, fill=True, facecolor=grey, edgecolor='none')
