"""Equivalente a parameters.regionOfInterest.RegionOfInterest."""
import warnings
from .region import Region
from ..setting.interference import Interference

class RegionOfInterest(Region):
    """Define a área de simulação e a estratégia de interferência de borda."""
    
    def __init__(self):
        super().__init__()
        self.interferenceRegionFactor = 1.0
        self.interference = Interference.none
        
        # Propriedades privadas (equivalente ao SetAccess = private do MATLAB)
        self._interferenceRegion = None
        self._placementRegion = None
        
        self.create_interference_region()

    def create_interference_region(self) -> None:
        """Cria a região de interferência baseada no fator de tamanho."""
        self._interferenceRegion = Region()
        self._interferenceRegion.origin2D = self.origin2D.copy()
        self._interferenceRegion.xSpan = self.xSpan * self.interferenceRegionFactor
        self._interferenceRegion.ySpan = self.ySpan * self.interferenceRegionFactor
        self._interferenceRegion.zSpan = self.zSpan * self.interferenceRegionFactor

    @property
    def interferenceRegion(self) -> Region:
        return self._interferenceRegion

    @property
    def placementRegion(self) -> Region:
        """Determina onde os usuários serão posicionados com base na estratégia de interferência."""
        if self.interference == Interference.regionContinuousUser:
            placement = self._interferenceRegion
            if self.interferenceRegionFactor <= 1:
                warnings.warn('warn:noInterfRegion - No interference region is created, but network elements are placed in it.', UserWarning)
        
        elif self.interference == Interference.regionIndependentUser:
            placement = self
            if self.interferenceRegionFactor <= 1:
                warnings.warn('warn:noInterfRegion - No interference region is created, but network elements are placed in it.', UserWarning)
        
        elif self.interference in (Interference.none, Interference.wraparound):
            placement = self
        
        else:
            warnings.warn('warning:intReg - No interference region placement strategy has been chosen. No users will be placed in the interference region.', UserWarning)
            placement = self
            
        return placement

    def check_parameters(self) -> None:
        """Verifica a compatibilidade das configurações da região."""
        # Se não há interferência de borda, mas um fator > 1 foi definido
        if (self.interference in (Interference.none, Interference.wraparound)) and self.interferenceRegionFactor != 1:
            warnings.warn('warn:intReg - An interference region factor is set, but no interference region will be created.', UserWarning)
            self.interferenceRegionFactor = 1.0
            
        # Se há interferência de borda, mas o fator é 1 (não cria região extra)
        elif (self.interference in (Interference.regionContinuousUser, Interference.regionIndependentUser)) and self.interferenceRegionFactor == 1:
            warn_msg = 'Interference region is chosen as border interference strategy, but the interference region factor is set to 1.\nNo interference region will be created.'
            warnings.warn('warn:intReg - ' + warn_msg, UserWarning)
            self.interference = Interference.none

        # Validações de tamanho
        if self.interferenceRegionFactor < 1:
            raise ValueError('err:intReg - The interference region cannot be smaller than the region of interest.')

        if self.xSpan <= 0 or self.ySpan <= 0:
            warnings.warn('warn:ROIsize - The size of the region of interest shoulb be a positive number.', UserWarning)

        if self.zSpan <= 0:
            warnings.warn('warn:ROIsize - The height of the ROI is 0 or smaller. All NEs with a height ~= 0 will be outside the ROI.', UserWarning)

    def plot_roi_border(self, color) -> None:
        """Desenha a borda da região usando matplotlib."""
        import matplotlib.pyplot as plt
        # Equivalente ao tools.drawLine2D
        plt.plot([self.xMin, self.xMin], [self.yMin, self.yMax], color=color)
        plt.plot([self.xMin, self.xMax], [self.yMin, self.yMin], color=color)
        plt.plot([self.xMax, self.xMax], [self.yMin, self.yMax], color=color)
        plt.plot([self.xMax, self.xMin], [self.yMax, self.yMax], color=color)
        
        plt.xlim(self._interferenceRegion.xMin, self._interferenceRegion.xMax)
        plt.ylim(self._interferenceRegion.yMin, self._interferenceRegion.yMax)