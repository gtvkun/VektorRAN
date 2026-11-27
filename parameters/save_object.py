"""Equivalente a parameters.SaveObject (Vienna 5G SL Simulator)."""
import warnings

class SaveObject:
    def __init__(self):
        self.losMapUEAnt = False
        self.isIndoor = False
        self.antennaBsMapper = False
        self.macroscopicFadingUEAnt = False
        self.wallLoss = False
        self.shadowFading = False
        self.antennaGain = False
        self.receivePower = False
        self.pathlossTableUEAnt = False
        self.feedback = False
        self.userScheduling = False
        self.postEqSinr = False
        self.postEqSignal = False
        self.postEqNoise = False
        self.postEqIni = False
        self.postEqInterference = False
        self.postEqSicPower = False
        self.postEqInterLayerInterference = False

    def check_parameters(self, params) -> None:
        if getattr(params, 'liteSimulation', False):
            if self.userScheduling:
                warnings.warn('warn:liteSave - Scheduling cannot be saved in lite simulation mode - no scheduling is performed.', UserWarning)
            if self.feedback:
                warnings.warn('warn:liteSave - Feedback cannot be saved in lite simulation mode - no fedback is calculated.', UserWarning)
            if self.postEqSinr:
                warnings.warn('warn:liteSave - Post-equalization SINR cannot be saved - it is not calculated in lite simulation.', UserWarning)
            if self.postEqSignal:
                warnings.warn('warn:liteSave - Post-equalization signal power cannot be saved - it is not calculated in lite simulation.', UserWarning)
            if self.postEqNoise:
                warnings.warn('warn:liteSave - Post-equalization noise power cannot be saved - it is not calculated in lite simulation.', UserWarning)
            if self.postEqIni:
                warnings.warn('warn:liteSave - Post-equalization INI power cannot be saved - it is not calculated in lite simulation.', UserWarning)
            if self.postEqInterference:
                warnings.warn('warn:liteSave - Post-equalization inter-base-station interference power cannot be saved - it is not calculated in lite simulation.', UserWarning)
            if self.postEqSicPower:
                warnings.warn('warn:liteSave - Post-equalization SIC interference power cannot be saved - it is not calculated in lite simulation.', UserWarning)
            if self.postEqInterLayerInterference:
                warnings.warn('warn:liteSave - Post-equalization inter-layer interference power cannot be saved - it is not calculated in lite simulation.', UserWarning)