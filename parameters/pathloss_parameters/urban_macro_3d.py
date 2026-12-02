"""Equivalente a parameters.pathlossParameters.UrbanMacro3D (Vienna 5G SL Simulator)."""
import warnings

from .parameters import Parameters
from ._stubs import UrbanMacro3D as _UrbanMacro3DModel


class UrbanMacro3D(Parameters):
    """Path loss urban macro 3D segundo 3GPP TR 36.873 (V12.0.0).

    Aplicabilidade: 2-6 GHz, altura UE 1.5-22.5 m, distância 2D 10-5000 m LOS,
    10-1000 m O2I, altura BS 25 m, altura média dos prédios 5-50 m, largura de
    rua 5-50 m.
    NOTE: a altura do UE do cenário O2I da norma não é considerada; usa-se a
    altura real da antena do usuário.

    see also macroscopicPathlossModel.UrbanMacro3D
    """

    def __init__(self):
        # largura média da rua em metros
        self.avgStreetWidth = 20
        # altura média dos prédios em metros
        self.avgBuildingHeight = 20
        # indicador LOS/NLOS
        self.isLos = False
        # indicador indoor/outdoor
        self.isIndoor = False

    def create_path_loss_model(self, params=None):
        """Cria o objeto macroscópico que calcula o path loss."""
        return _UrbanMacro3DModel(self.avgStreetWidth, self.avgBuildingHeight, self.isLos, self.isIndoor)

    def check_parameters(self):
        if self.avgBuildingHeight < 5 or self.avgBuildingHeight > 50:
            warnings.warn('The building height is outside of the applicable range of 5 to 50 m.')
        if self.avgStreetWidth < 5 or self.avgStreetWidth > 50:
            warnings.warn('The street width is outside of the applicable range of 5 to 50 m.')
