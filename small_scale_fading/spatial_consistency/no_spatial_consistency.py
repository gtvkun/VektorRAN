"""Equivalente a smallScaleFading.spatialConsistency.noSpatialConsistency (Vienna 5G SL Simulator)."""
from types import SimpleNamespace

from .._utils import mrandn


def no_spatial_consistency(nBS, nUE):
    """Cria valores N(0,1) sem correlação espacial para todos os pares BS/UE.

    Retorna struct (SimpleNamespace) com:
        LOS:  [nBS x nUE x 7] (7 LSPs)
        NLOS: [nBS x nUE x 6] (sem fator K)
        O2I:  [nBS x nUE x 6] (sem fator K)
    Ordem dos LSPs (3o eixo, 0-based): SF, K, DS, ASD, ASA, ZSD, ZSA (LOS);
    para NLOS/O2I o K é omitido.
    """
    LSP = SimpleNamespace()
    LSP.LOS = mrandn(nBS, nUE, 7)   # 7 LSPs
    LSP.NLOS = mrandn(nBS, nUE, 6)  # sem fator K -> 6 LSPs
    LSP.O2I = mrandn(nBS, nUE, 6)   # sem fator K -> 6 LSPs
    return LSP
