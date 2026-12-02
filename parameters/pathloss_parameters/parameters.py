"""Equivalente a parameters.pathlossParameters.Parameters (Vienna 5G SL Simulator)."""
from abc import ABC, abstractmethod


class Parameters(ABC):
    """Superclasse para parâmetros de modelos de path loss.

    see also parameters.PathlossModelContainer, macroscopicPathlossModel
    """

    @abstractmethod
    def create_path_loss_model(self, params):
        """Cria o objeto macroscópico que calcula o path loss.

        input:
            params: [1x1]parameters.Parameters
        output:
            pathLossModel: macroscopicPathlossModel.PathlossModel
        """

    def check_parameters(self):
        """Função check parameters vazia."""
        pass
