"""Equivalente a parameters.setting.SchedulerType."""
import enum

class SchedulerType(enum.IntEnum):
    roundRobin = 1
    bestCqi = 2
    qosAware = 3
    multiUser = 4