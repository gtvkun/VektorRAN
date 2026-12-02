"""Equivalente a parameters.SmallScaleParameters (Vienna 5G SL Simulator)."""
import warnings
from .setting.channel_model import ChannelModel

class SmallScaleParameters:
    def __init__(self):
        self.correlatedFading = True
        self.nSampleRbFreq = 1
        self.traceLengthSlots = 2000
        self.symbolTimes = 0.0
        self.regenerateChannelTrace = False
        self.verbosityLevel = 1
        self.pregenFFfileName = 'dataFiles/channelTraces/'

    def check_parameters(self, user_parameters, base_station_parameters) -> None:
        if self.symbolTimes != 0:
            warnings.warn('warn:LQM - The LQM cannot handle more than 1 channel value per RB in time.', UserWarning)
        if self.nSampleRbFreq != 1:
            warnings.warn('warn:LQM - The LQM cannot handle more than 1 channel value per RB in frequency.', UserWarning)
        if self.traceLengthSlots <= 0:
            warnings.warn('warn:setting - The trace lenth should be a rather big (at least 1000) positive value.', UserWarning)

        channel_models = [u.channelModel for u in user_parameters.values()]
        if any(cm == ChannelModel.AWGN for cm in channel_models):
            n_rx = [u.nRX for u in user_parameters.values()]
            n_tx = [u.nTX for u in user_parameters.values()]
            if any(rx > 1 for rx in n_rx) or any(tx > 1 for tx in n_tx):
                warnings.warn('warn:AWGNSISO - AWGN channel model can only be used for SISO transmission, some users have more than one transmit or receive antenna.', UserWarning)

            bs_n_rx = 0
            bs_n_tx = 0
            for bs in base_station_parameters.values():
                for ant in bs.antenna:
                    bs_n_rx = max(bs_n_rx, ant.nRX)
                    bs_n_tx = max(bs_n_tx, ant.nTX)
            if bs_n_rx > 1 or bs_n_tx > 1:
                warnings.warn('warn:AWGNSISO - AWGN channel model can only be used for SISO transmission, some base station antennas have more than one transmit or receive antenna.', UserWarning)