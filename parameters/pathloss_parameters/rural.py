"""Equivalente a parameters.pathlossParameters.Rural (Vienna 5G SL Simulator)."""
from .parameters import Parameters
from ._stubs import Rural as _RuralModel


class Rural(Parameters):
    """Path loss rural segundo 3GPP TS 36.942 subclausula 4.5.3 (modelo Hata, UMTS900).

    Aplicabilidade: distancia UE-BS de algumas centenas de metros a quilometros;
    pouco preciso para distancias curtas.

    see also macroscopicPathlossModel.Rural, parameters.PathlossModelContainer
    """

    def create_path_loss_model(self, params=None):
        """Cria o objeto macroscopico que calcula o path loss.

        input:
            params: [1x1]parameters.Parameters (nao usado)
        """
        return _RuralModel()
