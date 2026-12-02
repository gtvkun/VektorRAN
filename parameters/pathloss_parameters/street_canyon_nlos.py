"""Equivalente a parameters.pathlossParameters.StreetCanyonNLOS (Vienna 5G SL Simulator)."""
from .parameters import Parameters
from ._stubs import StreetCanyonNLOS as _StreetCanyonNLOSModel


class StreetCanyonNLOS(Parameters):
    """Urban micro street canyon NLOS segundo 3GPP TS 38.901 UMi - Street Canyon NLOS.

    Aplicabilidade: 0.5-100 GHz, altura do usuario 1.5-22.5 m, altura da BS 10 m,
    distancia 2D 10-5000 m.

    see also macroscopicPathlossModel.StreetCanyonNLOS, parameters.PathlossModelContainer
    """

    def create_path_loss_model(self, params=None):
        """Cria o objeto macroscopico que calcula o path loss.

        input:
            params: [1x1]parameters.Parameters (nao usado)
        """
        return _StreetCanyonNLOSModel()
