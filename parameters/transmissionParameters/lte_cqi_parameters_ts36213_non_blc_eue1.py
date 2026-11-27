from .cqi_parameters import CqiParameters
import numpy as np
import os

class LteCqiParametersTS36213NonBLCEUE1(CqiParameters):
    def __init__(self, transmission_parameters):
        super().__init__()
        cqi = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
        self.modulationType = [1, 2, 2, 2, 2, 2, 2, 3, 3, 3, 4, 4, 4, 4, 4, 4]
        self.modulationOrder = [0, 2, 2, 2, 2, 2, 2, 4, 4, 4, 6, 6, 6, 6, 6, 6]
        self.modulationName = ['None', 'QPSK', 'QPSK', 'QPSK', 'QPSK', 'QPSK', 'QPSK', '16QAM', '16QAM', '16QAM', '64QAM', '64QAM', '64QAM', '64QAM', '64QAM', '64QAM']
        self.codingRateX1024 = [0, 78, 120, 193, 308, 449, 602, 378, 490, 616, 466, 567, 666, 772, 873, 948]
        self.efficiency = [0, 0.1523, 0.2344, 0.3770, 0.6016, 0.8770, 1.1758, 1.4766, 1.9141, 2.4063, 2.7305, 3.3223, 3.9023, 4.5234, 5.1152, 5.5547]
        self.betaMIESMCalibration = [1, 3.07, 4.41, 0.6, 1.16, 1.06, 1.06, 0.87, 1.01, 1.04, 1.03, 1.11, 1.01, 1.07, 1, 1.05]
        self.nCqi = 16
        
        rv = transmission_parameters.redundancyVersion
        n_rv = len(rv)
        self.blerCurveFiles = [['' for _ in range(n_rv)] for _ in range(self.nCqi)]
        
        folder = os.path.join('dataFiles', 'AWGN_BLERs', 'TS36213NonBLCEUE1')
        for i_rv, rv_val in enumerate(rv):
            for i in range(1, self.nCqi):
                self.blerCurveFiles[i][i_rv] = os.path.join(folder, f'redundancyVersion{rv_val}', f'AWGN_1.4MHz_SISO_cqi{cqi[i]}_rv{rv_val}.mat')
        
        self.mapperBlerThreshold = transmission_parameters.mapperBlerThreshold
        self.mapperSinrThreshold = np.zeros((self.nCqi + 1, n_rv))