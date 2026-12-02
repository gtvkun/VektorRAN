"""Equivalente a parameters.resourceGrid.LTE."""
import numpy as np
import warnings
from .resource_grid import ResourceGrid
from ..setting.cyclic_prefix import CyclicPrefix


class LTE(ResourceGrid):
    """Grade de recursos para o padrão LTE."""
    
    def __init__(self, bandwidth_hz: float, slot_duration: float):
        # Verifica se a largura de banda é compatível com LTE
        valid_bandwidths = [1.4e6, 3e6, 5e6, 10e6, 15e6, 20e6]
        if not any(np.isclose(bandwidth_hz, bw) for bw in valid_bandwidths):
            warnings.warn('The bandwidth setting does not correspond to an LTE simulation. Possible bandwidth values are: 1.4MHz, 3MHz, 5MHz, 10MHz, 15MHz and 20MHz.', UserWarning)

        # Chama o construtor da superclasse
        super().__init__(slot_duration, bandwidth_hz)

        # Caso especial para largura de banda pequena (1.4 MHz)
        if bandwidth_hz == 1.4e6:
            self.nRBFreq = 6

        # Define os símbolos de referência por RB (para 1 a 8 antenas TX)
        self.referenceSymbolsPerRB = [4, 8, 8, 12, 8, 8, 8, 8]
        
        # Inicializa a propriedade do prefixo cíclico
        self._cyclic_prefix = None
        self.cyclic_prefix = CyclicPrefix.normal

    @property
    def cyclic_prefix(self) -> CyclicPrefix:
        return self._cyclic_prefix

    @cyclic_prefix.setter
    def cyclic_prefix(self, new_cyclic_prefix: CyclicPrefix):
        """Define o prefixo cíclico e a duração do símbolo de acordo com ele."""
        self._cyclic_prefix = new_cyclic_prefix
        
        if self._cyclic_prefix == CyclicPrefix.normal:
            self.symbolDurationS_base = self.sizeRbTimeS / 7
            cp_duration = 4.69e-6
            self.cpRatio = cp_duration / (self.symbolDurationS_base + cp_duration)
        elif self._cyclic_prefix == CyclicPrefix.extended:
            self.symbolDurationS_base = self.sizeRbTimeS / 6
            cp_duration = 16.67e-6
            self.cpRatio = cp_duration / (self.symbolDurationS_base + cp_duration)
        else:
            raise ValueError('Unknown cyclic prefix option, see parameters.setting.CyclicPrefix.')

    def getNSynchronizationRb(self, bandwidth_hz: float) -> np.ndarray:
        """Encontra os índices dos blocos de recursos com sinal de sincronização."""
        sync_rb = np.zeros(self.nRBFreq)
        h = self.nRBFreq // 2

        # Mapeamento de símbolos de sincronização para os RBs (0-based para Python)
        if np.isclose(bandwidth_hz, 1.4e6):
            sync_rb[:] = 1.0
        elif any(np.isclose(bandwidth_hz, bw) for bw in [3e6, 5e6, 15e6]):
            # MATLAB: h-2, h-1:h+3, h+4  -> Python: h-3, h-2:h+3, h+3
            if h - 3 >= 0:
                sync_rb[h - 3] = 0.5
            sync_rb[h - 2 : h + 3] = 1.0
            if h + 3 < self.nRBFreq:
                sync_rb[h + 3] = 0.5
        elif any(np.isclose(bandwidth_hz, bw) for bw in [10e6, 100e6]):
            # MATLAB: h-2:h+3 -> Python: h-3:h+3
            sync_rb[h - 3 : h + 3] = 1.0
            
        return sync_rb