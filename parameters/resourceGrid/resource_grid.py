"""Equivalente a parameters.resourceGrid.ResourceGrid."""
from abc import ABC, abstractmethod
import numpy as np
import warnings


class ResourceGrid(ABC):
    """Define os parâmetros da grade de recursos para a menor numerologia."""
    
    def __init__(self, slot_duration: float, bandwidth_hz: float):
        # Propriedades base (padrão LTE)
        self.subcarrierSpacingHz_base = 15e3
        self.nSubcarrierRb_base = 12
        self.symbolDurationS_base = 0.5e-3 / 7
        self.sizeRbTimeS = 0.5e-3
        self.usableBandwidth = 0.9
        self.cpRatio = 0.0
        
        # Propriedades dependentes (calculadas no construtor)
        self.nRBFreq = int(np.floor(bandwidth_hz * self.usableBandwidth / self.sizeRbFreqHz))
        self.nRBTime = int(np.floor(slot_duration / self.sizeRbTimeS))

    @property
    def nSubcarrierSlot_base(self) -> int:
        return self.nRBFreq * self.nSubcarrierRb_base

    @property
    def nSymbolRb_base(self) -> int:
        return int(np.floor(self.sizeRbTimeS / self.symbolDurationS_base))

    @property
    def nSymbolSlot_base(self) -> int:
        return self.nRBTime * int(np.floor(self.sizeRbTimeS / self.symbolDurationS_base))

    @property
    def nRBTot(self) -> int:
        return self.nRBFreq * self.nRBTime

    @property
    def nSymbolRBTot(self) -> int:
        return self.nSubcarrierRb_base * self.nSymbolRb_base

    @property
    def sizeRbFreqHz(self) -> float:
        return self.nSubcarrierRb_base * self.subcarrierSpacingHz_base

    # --- Métodos dependentes de numerologia ---
    def subcarrierSpacingHz(self, numerology: int) -> float:
        return self.subcarrierSpacingHz_base * (2 ** numerology)

    def nSubcarrierRb(self, numerology: int) -> float:
        return self.nSubcarrierRb_base / (2 ** numerology)

    def nSubcarrierSlot(self, numerology: int) -> float:
        return self.nSubcarrierSlot_base / (2 ** numerology)

    def nSymbolRb(self, numerology: int) -> float:
        return self.nSymbolRb_base * (2 ** numerology)

    def checkConfig(self, params) -> bool:
        """Verifica se todos os usuários e estações base têm numerologias compatíveis."""
        is_valid = True
        base_station_numerologies = []
        
        for bs in params.baseStationParameters.values():
            for ant in bs.antenna:
                base_station_numerologies.append(ant.numerology)
                
        user_numerologies = [ue.numerology for ue in params.userParameters.values()]
        
        base_station_numerologies = sorted(set(base_station_numerologies))
        user_numerologies = sorted(set(user_numerologies))
        
        if user_numerologies != base_station_numerologies:
            warnings.warn("There are basestation numerologies without matching users. Consider adding users with numerolgies matching to the basestations!", UserWarning)
            is_valid = False
            
        for i_numerology in user_numerologies:
            if self.nSubcarrierRb(i_numerology) % 1 != 0:
                warnings.warn(f"Numerology={i_numerology} is not supported. Consider using a different type of resource grid", UserWarning)
                is_valid = False
                
        return is_valid

    @staticmethod
    def generateResourceGrid(resource_type, bandwidth_hz: float, slot_duration: float) -> 'ResourceGrid':
        """Cria uma grade de recursos de acordo com o tipo especificado."""
        from ..setting.resource_grid import ResourceGrid as ResourceGridType
        from .lte import LTE
        
        if resource_type == ResourceGridType.LTE:
            return LTE(bandwidth_hz, slot_duration)
        elif resource_type == ResourceGridType.NR5G:
            raise NotImplementedError("5G resource grid not implemented")
        else:
            raise ValueError('This is not a valid resource grid type. See parameters.setting.ResourceGrid for valid options.')