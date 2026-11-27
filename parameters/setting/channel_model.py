"""Equivalente a parameters.setting.ChannelModel."""
import enum

class ChannelModel(enum.IntEnum):
    PedA = 1
    PedB = 2
    VehA = 3
    VehB = 4
    TU = 5
    extPedB = 6
    RA = 7
    HT = 8
    Rayleigh = 9
    AWGN = 10
    Quadriga = 11
    TR38901 = 12