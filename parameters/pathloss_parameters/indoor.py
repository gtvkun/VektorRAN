"""Equivalente a parameters.pathlossParameters.Indoor (Vienna 5G SL Simulator)."""
from .parameters import Parameters
from ._stubs import Indoor as _IndoorModel


class Indoor(Parameters):
    """Path loss indoor 3GPP TR 25.952 (V5.2.0), derivado do COST 231 indoor.

    Ambiente indoor com small/pico cells. Nenhum parametro adicional.
    NOTE: a perda de penetracao em paredes nao e considerada nesta implementacao.

    see also macroscopicPathlossModel.Indoor, parameters.PathlossModelContainer
    """

    def create_path_loss_model(self, params=None):
        """Cria o objeto macroscopico que calcula o path loss.

        input:
            params: [1x1]parameters.Parameters (nao usado)
        """
        return _IndoorModel()
