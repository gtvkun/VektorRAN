"""Equivalente a smallScaleFading.spatialConsistency (Vienna 5G SL Simulator).

Funções de consistência espacial para o modelo de canal 3GPP TR 38.901:
  filtering2D          - valores N(0,1) espacialmente consistentes por par BS/UE
  noSpatialConsistency - valores N(0,1) sem correlação espacial por par BS/UE
"""
from .filtering_2d import filtering_2d
from .no_spatial_consistency import no_spatial_consistency

__all__ = ['filtering_2d', 'no_spatial_consistency']
