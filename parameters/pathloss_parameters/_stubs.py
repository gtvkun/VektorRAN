"""Stubs para dependências de parameters.pathloss_parameters e
parameters.los_decision ainda não portadas (pacote macroscopicPathlossModel).

Os construtores apenas guardam os argumentos recebidos. UrbanMacro3D.get_c e
UrbanMacro5G.get_c estão implementados (cópia fiel do Vienna) porque são usados
por parameters.los_decision.
"""
import numpy as np


class _PathlossModelStub:
    def __init__(self, *args):
        self.args = args


class Fixed(_PathlossModelStub):
    """STUB: portar macroscopicPathlossModel.Fixed"""


class FreeSpace(_PathlossModelStub):
    """STUB: portar macroscopicPathlossModel.FreeSpace"""


class Indoor(_PathlossModelStub):
    """STUB: portar macroscopicPathlossModel.Indoor"""


class RayTracing(_PathlossModelStub):
    """STUB: portar macroscopicPathlossModel.RayTracing"""


class Rural(_PathlossModelStub):
    """STUB: portar macroscopicPathlossModel.Rural"""


class RuralMacro5G(_PathlossModelStub):
    """STUB: portar macroscopicPathlossModel.RuralMacro5G"""


class StreetCanyon(_PathlossModelStub):
    """STUB: portar macroscopicPathlossModel.StreetCanyon"""


class StreetCanyonNLOS(_PathlossModelStub):
    """STUB: portar macroscopicPathlossModel.StreetCanyonNLOS"""


class SuburbanMacroCost(_PathlossModelStub):
    """STUB: portar macroscopicPathlossModel.SuburbanMacroCost"""


class Urban(_PathlossModelStub):
    """STUB: portar macroscopicPathlossModel.Urban"""


class UrbanMacroCost(_PathlossModelStub):
    """STUB: portar macroscopicPathlossModel.UrbanMacroCost"""


class UrbanMicro3D(_PathlossModelStub):
    """STUB: portar macroscopicPathlossModel.UrbanMicro3D"""


class UrbanMicroCost(_PathlossModelStub):
    """STUB: portar macroscopicPathlossModel.UrbanMicroCost"""


class UrbanMacro3D(_PathlossModelStub):
    """STUB: portar macroscopicPathlossModel.UrbanMacro3D"""

    @staticmethod
    def get_c(nLinks, outDistance, UEantennaHeightm):
        # cópia fiel de macroscopicPathlossModel.UrbanMacro3D.getC
        # (3GPP TR 36.873 V12.0.0 Table 7.2-2)
        outDistance = np.asarray(outDistance, dtype=float).ravel(order='F')
        UEantennaHeightm = np.asarray(UEantennaHeightm, dtype=float).ravel(order='F')
        g = np.zeros(nLinks)
        C = np.zeros(nLinks)
        isUEhigh = (UEantennaHeightm > 13) & (UEantennaHeightm < 23)
        iCalcG = (outDistance > 18) & isUEhigh
        g[iCalcG] = 1.25e-6 * outDistance[iCalcG] ** 3 * np.exp(-outDistance[iCalcG] / 150)
        C[isUEhigh] = ((UEantennaHeightm[isUEhigh] - 13) / 10) ** 1.5 * g[isUEhigh]
        return C


class UrbanMacro5G(_PathlossModelStub):
    """STUB: portar macroscopicPathlossModel.UrbanMacro5G"""

    @staticmethod
    def get_c(outDistance, UEantennaHeightm, nLinks):
        # cópia fiel de macroscopicPathlossModel.UrbanMacro5G.getC
        outDistance = np.asarray(outDistance, dtype=float).ravel(order='F')
        UEantennaHeightm = np.asarray(UEantennaHeightm, dtype=float).ravel(order='F')
        C = np.zeros(nLinks)
        isUEhigh = (UEantennaHeightm > 13) & (UEantennaHeightm < 23)
        iCalcG = (outDistance > 18) & isUEhigh
        C[iCalcG] = ((UEantennaHeightm[iCalcG] - 13) / 10) ** 1.5
        return C
