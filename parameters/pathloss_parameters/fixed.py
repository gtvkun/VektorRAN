"""Equivalente a parameters.pathlossParameters.Fixed (Vienna 5G SL Simulator)."""
import warnings

from .parameters import Parameters
from ._stubs import Fixed as _FixedModel


class Fixed(Parameters):
    """Path loss fixo com valor fixedPathLossdB.

    see also macroscopicPathlossModel.Fixed, parameters.PathlossModelContainer
    """

    def __init__(self):
        # valor fixo de path loss em dB
        # [1x1]double
        self.fixedPathLossdB = 50

    def create_path_loss_model(self, params=None):
        """Cria o objeto macroscópico que calcula o path loss."""
        return _FixedModel(self.fixedPathLossdB)

    def check_parameters(self):
        # verifica se o path loss é positivo
        if self.fixedPathLossdB < 0:
            warnings.warn('The fixed path loss has a negative value, this will be a path gain in the simulation.')
