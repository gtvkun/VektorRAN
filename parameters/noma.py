"""Equivalente a parameters.Noma (Vienna 5G SL Simulator)."""
import warnings
from .setting.must_idx import MUSTIdx
from .setting.spectrum_scheduler_type import SpectrumSchedulerType

class Noma:
    def __init__(self):
        self.interferenceFactorSic = 0.0
        self.deltaPairdB = 15.0
        self.mustIdx = MUSTIdx.Idx00
        self.abortLowCqi = False

    def check_parameters(self, params) -> None:
        if self.mustIdx != MUSTIdx.Idx00:
            if params.schedulerParameters.spectrumScheduler != SpectrumSchedulerType.none:
                warnings.warn('warn:NOMADSS - NOMA is not compatible with multiple technologies at a base station. NOMA is cancelled.', UserWarning)
                self.mustIdx = MUSTIdx.Idx00
            if params.calculateIni:
                warnings.warn('warn:NOMAINI - NOMA is not compatible with inter-numerology interference. NOMA is cancelled.', UserWarning)
                self.mustIdx = MUSTIdx.Idx00