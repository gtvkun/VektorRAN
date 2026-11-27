"""Equivalente a parameters.setting.CqiParameterType."""
import enum

class CqiParameterType(enum.IntEnum):
    Cqi64QAM = 1
    Cqi256QAM = 2
    Cqi1024QAM = 3