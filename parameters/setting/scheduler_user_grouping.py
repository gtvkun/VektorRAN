"""Equivalente a parameters.setting.SchedulerUserGrouping."""
import enum

class SchedulerUserGrouping(enum.IntEnum):
    SUS = 1
    SPRS = 3
    EXHAUSTIVE = 4