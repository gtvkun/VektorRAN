"""Equivalente a parameters.channelModel.LinkState (Vienna 5G SL Simulator)."""
import enum


class LinkState(enum.IntEnum):
    """Estados de enlace possíveis para o modelo de canal 3GPP TR 38.901.

    initial author: Armand Nabavi

    see also smallScaleFading.QuadrigaContainer
    """
    # Line of Sight
    LOS = 1
    # Non Line of Sight
    NLOS = 2
    # Outdoor to Indoor
    O2I = 3
