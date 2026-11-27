from .cqi_parameters import CqiParameters
import numpy as np
import os

class LteCqiParametersTS36213NonBLCEUE2(CqiParameters):
    def __init__(self, transmission_parameters):
        super().__init__()
        cqi = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
        self.modulationType = [1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 4, 4, 5, 5, 5, 5]
        self.modulationOrder = [0, 2, 2, 2, 4, 4, 4, 6, 6, 6, 6, 6, 8, 8, 8, 8]
        self.modulationName = ['None', 'QPSK', 'QPSK', 'QPSK', '16QAM', '16QAM', '16QAM', '64QAM', '64QAM', '64QAM', '64QAM', '64QAM', '256QAM', '256QAM', '256QAM', '256QAM']
        self.codingRateX1024 = [0, 78, 193, 449, 378, 490, 616, 466, 567, 666, 772, 873, 711, 797, 885, 948]
        self.efficiency = [0, 0.1523, 0.3770, 0.8770, 1.4766, 1.9141, 2.4063, 2.7305, 3.3223, 3.9023, 4.5234, 5.1152, 5.5547, 6.2266, 6.9141, 7.4063]
        self.betaMIESMCalibration = [1, 3.07, 0.6, 1.06, 0.87, 1.01, 1.04, 1.03, 1.11, 1.01, 1.07, 1, 1.19, 0.92, 0.97, 1.12]
        self.nCqi = 16
        
        self.blerCurveFiles = [['' for _ in range(1)] for _ in range(self.nCqi)]
        folder = os.path.join('dataFiles', 'AWGN_BLERs', 'TS36213NonBLCEUE2')
        for i in range(1, self.nCqi):
            self.blerCurveFiles[i][0] = os.path.join(folder, f'AWGN_1.4MHz_SISO_cqi{cqi[i]}.mat')
            
        self.mapperBlerThreshold = transmission_parameters.mapperBlerThreshold
        self.mapperSinrThreshold = np.zeros((self.nCqi + 1, 1))