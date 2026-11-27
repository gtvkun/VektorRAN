"""Equivalente a parameters.setting.SpectrumSchedulerType."""
import enum

class SpectrumSchedulerType(enum.IntEnum):
    none = 1
    static = 2
    dynamicUser = 3
    dynamicTraffic = 4