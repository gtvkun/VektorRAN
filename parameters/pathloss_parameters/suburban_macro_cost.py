"""Equivalente a parameters.pathlossParameters.SuburbanMacroCost (Vienna 5G SL Simulator)."""
from .parameters import Parameters
from ._stubs import SuburbanMacroCost as _SuburbanMacroCostModel


class SuburbanMacroCost(Parameters):
    """Macro celula suburbana segundo COST-231 (COST-Hata, COST 231 cap. 4).

    Aplicabilidade: 1500-2000 MHz, altura BS 30-200 m, altura UE 1-10 m,
    distancia 1-20 km.

    see also macroscopicPathlossModel.SuburbanMacroCost, parameters.PathlossModelContainer
    """

    def create_path_loss_model(self, params=None):
        """Cria o objeto macroscopico que calcula o path loss.

        input:
            params: [1x1]parameters.Parameters (nao usado)
        """
        return _SuburbanMacroCostModel()
