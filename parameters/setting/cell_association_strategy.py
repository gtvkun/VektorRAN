"""Equivalente a parameters.setting.CellAssociationStrategy."""
import enum

class CellAssociationStrategy(enum.IntEnum):
    maxReceivePower = 1
    maxSINR = 2