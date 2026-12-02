"""Equivalente a parameters.pathlossParameters.UrbanMicroCost (Vienna 5G SL Simulator)."""
from .parameters import Parameters
from ._stubs import UrbanMicroCost as _UrbanMicroCostModel


class UrbanMicroCost(Parameters):
    """Urban micro segundo TR 25 996 V6.1.0 (baseado no COST 231 Walfisch-Ikegami).

    LOS ou NLOS via isLos. Distância BS-BS < 1 km, antena da BS na altura dos
    telhados, 800-1900 MHz. Parâmetros fixos: altura BS 12.5 m, prédios 12 m,
    distância entre prédios 50 m, rua 25 m, UE 1.5 m, orientação 30 graus,
    centro metropolitano.

    see also macroscopicPathlossModel.UrbanMicroCost
    """

    def __init__(self):
        # indicador LOS/NLOS
        self.isLos = False

    def create_path_loss_model(self, params=None):
        """Cria o objeto macroscópico que calcula o path loss."""
        return _UrbanMicroCostModel(self.isLos)
