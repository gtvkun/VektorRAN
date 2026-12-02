"""Equivalente a parameters.pathlossParameters.RuralMacro5G (Vienna 5G SL Simulator)."""
import warnings

from .parameters import Parameters
from ._stubs import RuralMacro5G as _RuralMacro5GModel


class RuralMacro5G(Parameters):
    """Path loss rural segundo 3GPP TS 38.901 RMa.

    Aplicabilidade: 0.5-30 GHz, altura UE 1-20 m, altura BS 10-150 m,
    altura média de prédios 5-50 m, largura média de rua 5-50 m,
    distância 2D 10-5000 m.

    see also macroscopicPathlossModel.RuralMacro5G
    """

    def __init__(self):
        # indicador LOS/NLOS, [1x1]logical
        self.isLos = False
        # largura média da rua, [1x1]double
        self.avgStreetWidth = 20
        # altura média dos prédios em metros, [1x1]double
        self.avgBuildingHeight = 5

    def create_path_loss_model(self, params=None):
        """Cria o objeto macroscópico que calcula o path loss."""
        return _RuralMacro5GModel(self.avgStreetWidth, self.avgBuildingHeight, self.isLos)

    def check_parameters(self):
        # verifica a faixa de aplicabilidade dos parâmetros do modelo
        if self.avgStreetWidth < 5 or self.avgStreetWidth > 50:
            warnings.warn('The street width is outside of the applicability range of the model. ')
        if self.avgBuildingHeight < 5 or self.avgBuildingHeight > 50:
            warnings.warn('The averageBuildingHeightm is not in the applicability range of the model. ')
