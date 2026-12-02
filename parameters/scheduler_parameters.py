"""Equivalente a parameters.SchedulerParameters (Vienna 5G SL Simulator)."""
import warnings
from .setting.scheduler_type import SchedulerType
from .setting.scheduler_user_grouping import SchedulerUserGrouping
from .setting.must_idx import MUSTIdx
from .setting.spectrum_scheduler_type import SpectrumSchedulerType
from .scheduler_grouping_parameters import SchedulerGroupingParameters

class SchedulerParameters:
    def __init__(self):
        self.type = SchedulerType.roundRobin
        self.spectrumScheduler = SpectrumSchedulerType.none
        self.spectrumWeigths = {}
        self.groupingParameters = SchedulerGroupingParameters()
        self.qasLatencyBase = 1.05
        self.qasReliabilityBase = 2.0
        self.qasDesiredFairness = 0.7

    def check_parameters(self, params) -> None:
        if self.type == SchedulerType.multiUser:
            g_params = self.groupingParameters
            if g_params.nSlotsGroupingConstant < 1:
                raise ValueError("nSlotsGroupingConstant needs to be >= 1")
            if g_params.maxGroupSize < 0:
                raise ValueError("maxGroupSize needs to be positive")
            
            if params.calculateIni:
                warnings.warn('warn:MUINI - Multi user scheduler is not compatible with inter-numerology interference. INI calculation is cancelled.', UserWarning)
                params.calculateIni = False

            if params.noma.mustIdx != MUSTIdx.Idx00:
                warnings.warn('warn:MUINI - Multi user scheduler is not compatible with NOMA. NOMA is cancelled.', UserWarning)
                params.noma.mustIdx = MUSTIdx.Idx00

            if g_params.userGrouping == SchedulerUserGrouping.SUS:
                if not (0 <= g_params.susAlpha <= 1):
                    raise ValueError("susAlpha needs to be inbetween 0 and 1")
            elif g_params.userGrouping == SchedulerUserGrouping.SPRS:
                if not (0 <= g_params.sprsMaxCorrelation <= 1):
                    raise ValueError("sprsMaxCorrelation needs to be inbetween 0 and 1")
                if not (0 <= g_params.sprsSkipProbability <= 1):
                    raise ValueError("sprsSkipProbability needs to be inbetween 0 and 1")
                if not (0 <= g_params.spsrFactorA <= 1):
                    raise ValueError("spsrFactorA needs to be inbetween 0 and 1")
                if not (0 <= g_params.sprsFactorB <= 1):
                    raise ValueError("sprsFactorB needs to be inbetween 0 and 1")

        if self.type == SchedulerType.qosAware:
            if not (0 <= self.qasDesiredFairness <= 1):
                warnings.warn('warn:Jain - Desired fairness qasDesiredFairness should be a value between 0 and 1.', UserWarning)