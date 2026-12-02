"""Equivalente a parameters.pathlossParameters.FreeSpace (Vienna 5G SL Simulator)."""
import warnings

from .parameters import Parameters
from ._stubs import FreeSpace as _FreeSpaceModel


class FreeSpace(Parameters):
    """Path loss de espaço livre com expoente alpha.

    see also macroscopicPathlossModel.FreeSpace, parameters.PathlossModelContainer
    """

    def __init__(self):
        # expoente de path loss para o modelo FreeSpace
        # [1x1]double; se < 2, um warning é emitido e a simulação continua
        self.alpha = 2

    def create_path_loss_model(self, params=None):
        """Cria o objeto macroscópico que calcula o path loss."""
        return _FreeSpaceModel(self.alpha)

    def check_parameters(self):
        # verifica alpha de espaço livre
        if self.alpha < 2:
            warnings.warn('The free space pathloss exponent is smaller than 2, this could lead to unreliable results.')
