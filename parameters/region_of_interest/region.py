"""Equivalente a parameters.regionOfInterest.Region."""
import numpy as np

class Region:
    """Classe básica para uma região geométrica."""
    
    def __init__(self):
        # Coordenada [x, y] do centro da região em metros
        self.origin2D = np.array([0.0, 0.0])
        
        # Comprimento (x), largura (y) e altura (z) em metros
        self.xSpan = 1000.0
        self.ySpan = 1000.0
        self.zSpan = 100.0

    @property
    def xMin(self) -> float:
        return -self.xSpan / 2 + self.origin2D[0]

    @property
    def xMax(self) -> float:
        return self.xSpan / 2 + self.origin2D[0]

    @property
    def yMin(self) -> float:
        return -self.ySpan / 2 + self.origin2D[1]

    @property
    def yMax(self) -> float:
        return self.ySpan / 2 + self.origin2D[1]