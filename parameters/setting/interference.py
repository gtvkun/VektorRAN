"""Equivalente a parameters.setting.Interference."""
import enum

class Interference(enum.IntEnum):
    regionContinuousUser = 1
    regionIndependentUser = 2
    wraparound = 3
    none = 4