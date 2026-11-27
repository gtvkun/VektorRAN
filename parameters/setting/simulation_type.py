"""Equivalente a parameters.setting.SimulationType."""
import enum

class SimulationType(enum.Enum):
    local = "local"
    parallel = "parallel"