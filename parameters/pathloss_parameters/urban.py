"""Equivalente a parameters.pathlossParameters.Urban (Vienna 5G SL Simulator)."""
from .parameters import Parameters
from ._stubs import Urban as _UrbanModel


class Urban(Parameters):
    """Path loss urbano segundo 3GPP TS 36.942 subcláusula 4.5.2.

    Área urbana veicular fora do núcleo de prédios altos (também 3GPP TR 101
    110 V.3.2.0, B.1.8.3). Descreve o pior caso NLOS. A diferença entre a
    altura média dos prédios e a altura da antena do UE é fixada em 10.5 m.
    Aplicabilidade: altura da BS acima do telhado 0-50 m; distância de
    algumas centenas de metros a quilômetros.

    see also macroscopicPathlossModel.Urban
    """

    def __init__(self):
        # altura média dos prédios em metros
        self.avgBuildingHeight = 20

    def create_path_loss_model(self, params=None):
        """Cria o objeto macroscópico que calcula o path loss."""
        return _UrbanModel(self.avgBuildingHeight)
