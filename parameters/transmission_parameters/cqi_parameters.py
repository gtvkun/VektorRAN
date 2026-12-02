"""Equivalente a parameters.transmissionParameters.CqiParameters."""
import numpy as np
import warnings

class CqiParameters:
    def __init__(self):
        self.modulationType = []
        self.modulationOrder = []
        self.modulationName = []
        self.codingRateX1024 = []
        self.efficiency = []
        self.nCqi = 0
        self.betaMIESMCalibration = []
        self.blerCurveFiles = []
        self.mapperSinrThreshold = []
        self.mapperBlerThreshold = 0.1
        self.isMapperInitialized = False

    def _check_cqi(self, cqi):
        if cqi is not None:
            if not np.all((cqi >= 0) & (cqi <= (self.nCqi - 1))):
                raise ValueError(f'Input CQI values must be in the range from 0 to {self.nCqi - 1}.')
            return True
        return False

    def getModulationType(self, cqi=None):
        if self._check_cqi(cqi): return np.array(self.modulationType)[cqi]
        return np.array(self.modulationType)

    def getModulationOrder(self, cqi=None):
        if self._check_cqi(cqi): return np.array(self.modulationOrder)[cqi]
        return np.array(self.modulationOrder)

    def getModulationName(self, cqi=None):
        if self._check_cqi(cqi): 
            return self.modulationName[cqi] if isinstance(cqi, (int, np.integer)) else [self.modulationName[i] for i in cqi]
        return self.modulationName

    def getCodingRateX1024(self, cqi=None):
        if self._check_cqi(cqi): return np.array(self.codingRateX1024)[cqi]
        return np.array(self.codingRateX1024)

    def getEfficiency(self, cqi=None):
        if self._check_cqi(cqi): return np.array(self.efficiency)[cqi]
        return np.array(self.efficiency)

    def getBetaMIESMCalibration(self, cqi=None):
        if self._check_cqi(cqi): return np.array(self.betaMIESMCalibration)[cqi]
        return np.array(self.betaMIESMCalibration)

    def getBlerCurveFiles(self, cqi=None, rv=0):
        if self._check_cqi(cqi):
            if isinstance(cqi, (int, np.integer)): return self.blerCurveFiles[cqi][rv]
            return [self.blerCurveFiles[i][rv] for i in cqi]
        return self.blerCurveFiles

    def cqiToSinr(self, cqi, rv):
        if not self.isMapperInitialized: raise RuntimeError('CQI mapper is not initialized!')
        if not self._check_cqi(cqi): raise ValueError('CQI cannot be None.')
        cqi_ = np.array(cqi).reshape(-1)
        alpha = 0.5
        sinr_ = (1 - alpha) * self.mapperSinrThreshold[cqi_, rv] + alpha * self.mapperSinrThreshold[cqi_ + 1, rv]
        return sinr_.reshape(np.shape(cqi))

    def sinrToCqi(self, sinr, rv):
        if not self.isMapperInitialized: raise RuntimeError('CQI mapper is not initialized!')
        sinr_ = np.array(sinr).reshape(-1)
        threshold = self.mapperSinrThreshold[:self.nCqi, rv]
        cqi_ = np.sum(sinr_[:, np.newaxis] >= threshold[np.newaxis, :], axis=1) - 1
        return cqi_.reshape(np.shape(sinr))

    def setCqiMapperParameters(self, blerCurves):
        # (Implementação simplificada, pois depende do BlerCurves que ainda não temos)
        n_rv = len(blerCurves.blerCurves[0]) if hasattr(blerCurves, 'blerCurves') else 1
        self.mapperSinrThreshold = np.zeros((self.nCqi + 1, n_rv))
        self.isMapperInitialized = True