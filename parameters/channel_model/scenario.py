"""Equivalente a parameters.channelModel.Scenario (Vienna 5G SL Simulator)."""
import enum


class Scenario(enum.IntEnum):
    """Cenários implementados para o modelo de canal 3GPP TR 38.901.

    initial author: Armand Nabavi

    see also smallScaleFading.QuadrigaContainer
    """
    # Urban Micro Street Canyon
    UMi = 1
    # Urban Macro
    UMa = 2
    # Rural Macro
    RMa = 3
    # a implementar: Indoor Office, InF
