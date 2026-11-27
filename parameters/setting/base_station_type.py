"""Equivalente a parameters.setting.BaseStationType."""
import enum

class BaseStationType(enum.IntEnum):
    macro = 1
    pico = 2
    femto = 3

    @classmethod
    def get_length(cls) -> int:
        return len(cls)