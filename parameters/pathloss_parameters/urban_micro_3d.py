"""Equivalente a parameters.pathlossParameters.UrbanMicro3D (Vienna 5G SL Simulator)."""
from .parameters import Parameters
from ._stubs import UrbanMicro3D as _UrbanMicro3DModel


class UrbanMicro3D(Parameters):
    """Path loss urban micro 3D segundo 3GPP TR 36.873 (V12.0.0).

    Aplicabilidade: 2-6 GHz, distância 2D 10-5000 m LOS, 10-2000 m NLOS,
    10-1000 m O2I, altura BS 10 m, altura UE 1.5-22.5 m.
    NOTE: a altura do UE do cenário O2I da norma não é considerada.

    see also macroscopicPathlossModel.UrbanMicro3D
    """

    def __init__(self):
        # indicador LOS/NLOS
        self.isLos = False
        # indicador indoor/outdoor
        self.isIndoor = False

    def create_path_loss_model(self, params=None):
        """Cria o objeto macroscópico que calcula o path loss."""
        return _UrbanMicro3DModel(self.isLos, self.isIndoor)
