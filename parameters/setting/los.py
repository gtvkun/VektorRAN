"""Equivalente a parameters.setting.Los."""
import enum

class Los(enum.IntEnum):
    NLOS = 1
    LOS = 2

    @classmethod
    def get_length(cls) -> int:
        return len(cls)