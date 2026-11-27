from .layer_mapping import LayerMapping
class UlLayerMappingLte(LayerMapping):
    def __init__(self): super().__init__(2, 4)
    @staticmethod
    def check_mapping(n_codewords: int, n_layers: int) -> bool:
        if n_codewords == 1: return 1 <= n_layers <= 4 and n_layers != 3
        elif n_codewords == 2: return 2 <= n_layers <= 4
        return False