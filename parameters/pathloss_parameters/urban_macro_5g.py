"""Equivalente a parameters.pathlossParameters.UrbanMacro5G (Vienna 5G SL Simulator)."""
from .parameters import Parameters
from ._stubs import UrbanMacro5G as _UrbanMacro5GModel


class UrbanMacro5G(Parameters):
    """Path loss urbano 3GPP TR 38.901 UMa.

    Faixas: 0.5-100 GHz, altura UE 1.5-22.5 m, altura BS 10-150 m,
    distância 2D 10-5000 m.

    see also macroscopicPathlossModel.UrbanMacro5G
    """

    def __init__(self):
        # indicador LOS/NLOS
        self.isLos = False

    def create_path_loss_model(self, params=None):
        """Cria o objeto macroscópico que calcula o path loss."""
        return _UrbanMacro5GModel(self.isLos)
