"""Equivalente a parameters.transmissionParameters.LayerMapping."""
from abc import ABC, abstractmethod
import numpy as np

class LayerMapping(ABC):
    def __init__(self, max_n_codewords: int, max_n_layers: int):
        self.maxNCodewords = max_n_codewords
        self.maxNLayers = max_n_layers

    @staticmethod
    @abstractmethod
    def check_mapping(n_codewords: int, n_layers: int) -> bool:
        pass

    def decide_for_n_layer(self, rank_indicator: int) -> tuple[int, int]:
        n_layers = min(self.maxNLayers, rank_indicator)
        n_codewords = min(self.maxNCodewords, n_layers)
        return n_layers, n_codewords

    @staticmethod
    def get_mapping(n_codewords: int, n_layers: int) -> list:
        if n_codewords == 1:
            return [list(range(1, n_layers + 1))]
        elif n_codewords == 2:
            return [
                list(range(1, n_layers // 2 + 1)),
                list(range(n_layers // 2 + 1, n_layers + 1))
            ]
        else:
            raise ValueError('LAYERMAPPING:invalidParameters - 1 <= nCodewords <= 2 must hold')

    @staticmethod
    def get_n_layers_per_codeword(n_codewords: int, n_layers: int) -> list[int]:
        if n_codewords == 1:
            return [n_layers]
        elif n_codewords == 2:
            return [n_layers // 2, int(np.ceil(n_layers / 2))]
        else:
            raise ValueError('LAYERMAPPING:invalidParameters - 1 <= nCodewords <= 2 must hold')

    @staticmethod
    def generate_layer_mapping(layer_type) -> 'LayerMapping':
        from ..setting.layer_mapping_type import LayerMappingType
        from .dl_layer_mapping_lte import DlLayerMappingLte
        from .ul_layer_mapping_lte import UlLayerMappingLte
        from .dl_layer_mapping_5g import DlLayerMapping5G
        from .ul_layer_mapping_5g import UlLayerMapping5G

        if layer_type == LayerMappingType.DLLTE:
            return DlLayerMappingLte()
        elif layer_type == LayerMappingType.ULLTE:
            return UlLayerMappingLte()
        elif layer_type == LayerMappingType.DL5G:
            return UlLayerMapping5G() # Nota: O Vienna original tem um pequeno bug aqui, mas mantivemos igual
        elif layer_type == LayerMappingType.UL5G:
            return DlLayerMapping5G() # Nota: mesmo bug
        else:
            raise ValueError('LAYERMAPPING:unsupportedType - Please select a layer mapping type from LayerMappingType.')