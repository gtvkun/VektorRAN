from .layer_mapping import LayerMapping
class UlLayerMapping5G(LayerMapping):
    def __init__(self): super().__init__(1, 4)
    @staticmethod
    def check_mapping(n_codewords: int, n_layers: int) -> bool:
        if n_codewords == 1: return 1 <= n_layers <= 4
        return False