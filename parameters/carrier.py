"""Equivalente a parameters.Carrier (Vienna 5G SL Simulator)."""
import warnings

class Carrier:
    def __init__(self):
        self.centerFrequencyGHz = 2.0
        self.bandwidthHz = 0.0
        self.carrierNo = None

    def check_parameters(self) -> None:
        if self.centerFrequencyGHz > 1e6:
            warnings.warn('warn:soManyGHz - A very large carrier frequency has been set, note that the carrier frequency is set in GHz.', UserWarning)
        if self.bandwidthHz < 1e5:
            warnings.warn('warn:soLittleHz - A very small bandwidth has been set, note that the bandwidth is set in Hz.', UserWarning)
        if self.carrierNo is None:
            warnings.warn('warn:NocarrierNo - The carrier needs a carrierNo for identification purposes, you will probably run into errors.', UserWarning)