"""Equivalente a parameters.setting.Indoor."""
import enum

class Indoor(enum.IntEnum):
    outdoor = 1
    indoor = 2

    @classmethod
    def get_length(cls) -> int:
        return len(cls)