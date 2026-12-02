from .layer_mapping import LayerMapping
class DlLayerMapping5G(LayerMapping):
    def __init__(self): super().__init__(2, 8)
    @staticmethod
    def check_mapping(n_codewords: int, n_layers: int) -> bool:
        if n_codewords == 1: return 1 <= n_layers <= 4
        elif n_codewords == 2: return 5 <= n_layers <= 8
        return False