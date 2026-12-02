"""Equivalente a parameters.SchedulerGroupingParameters (Vienna 5G SL Simulator)."""
from .setting.scheduler_user_grouping import SchedulerUserGrouping

class SchedulerGroupingParameters:
    def __init__(self):
        self.userGrouping = SchedulerUserGrouping.SUS
        self.nSlotsGroupingConstant = 5
        self.maxGroupSize = 0
        self.susAlpha = 0.2
        self.sprsMaxCorrelation = 0.9
        self.sprsSkipProbability = 0.90
        self.spsrFactorA = 1
        self.sprsFactorB = 0