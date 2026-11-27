"""Equivalente a parameters.setting.LayerMappingType."""
import enum

class LayerMappingType(enum.IntEnum):
    DLLTE = 1
    ULLTE = 2
    DL5G = 3
    UL5G = 4