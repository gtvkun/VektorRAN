"""Equivalente a tools.MiesmAverager (Vienna 5G SL Simulator).

Mutual Information Effective SINR Mapping (MIESM): mapeia vários valores de
SINR em um SINR efetivo com desempenho de BLER AWGN equivalente:
  - cada SINR é transformado em informação mútua (curva de capacidade calibrada)
  - os valores transformados são promediados linearmente
  - a média é transformada de volta ao domínio de SINR (SINR efetivo)

NOTE: valores de ``modulationType`` são mantidos como no Vienna (1-based);
a linha correspondente nas matrizes é ``modulationType - 1``.
"""
import os

import numpy as np

from .hidden_handle import HiddenHandle


def _interp1(x, y, xi):
    """interp1 linear do MATLAB: NaN fora do intervalo [min(x), max(x)]."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    xi = np.asarray(xi, dtype=float)
    order = np.argsort(x, kind='stable')
    x, y = x[order], y[order]
    yi = np.interp(xi, x, y)
    yi = np.where((xi < x[0]) | (xi > x[-1]) | np.isnan(xi), np.nan, yi)
    return yi


def _interp1_extrap(x, y, xi):
    """interp1(x, y, xi, 'linear', 'extrap') do MATLAB (escalar xi)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x[0] <= xi <= x[-1]:
        return float(np.interp(xi, x, y))
    if xi > x[-1]:
        x0, x1, y0, y1 = x[-2], x[-1], y[-2], y[-1]
    else:
        x0, x1, y0, y1 = x[0], x[1], y[0], y[1]
    return float(y0 + (y1 - y0) * (xi - x0) / (x1 - x0))


class MiesmAverager(HiddenHandle):
    """Promediador de SINR via MIESM.

    Propriedades (SetAccess privado no Vienna):
        mutualInformationMatrix: [N1 x M1]double curvas de MI por tipo de modulação
        inverseSinrMatrix:       [N2 x M2]double SINR para o mapeamento inverso
        sinrList:                [M1]double SINRs (dB) das curvas de MI
        miList:                  [M2]double valores de MI do mapeamento inverso
        cqiParameters:           parameters.transmission_parameters.CqiParameters
        fastAveraging:           bool
        sinrResolution, sinrMin, miResolution, miMin: float
    """

    def __init__(self, cqiParameters, file=None, fastAveraging=None):
        """
        input:
            cqiParameters: parameters.transmission_parameters.CqiParameters
            file:          caminho do .mat com 'BICM_capacity_tables'
            fastAveraging: bool usar média rápida (só aceita bool, como islogical no Vienna)
        """
        self.mutualInformationMatrix = None
        self.inverseSinrMatrix = None
        self.sinrList = None
        self.miList = None
        self.cqiParameters = None
        self.fastAveraging = False
        self.sinrResolution = None
        self.sinrMin = None
        self.miResolution = None
        self.miMin = None

        if len(np.atleast_1d(cqiParameters.getBetaMIESMCalibration())) < cqiParameters.nCqi:
            raise ValueError('MiesmAverager:invalidCalibrationParameters - '
                             'property betaMIESMCalibration of cqiParameters must contain values')

        self.cqiParameters = cqiParameters
        self.sinrResolution = 0.01

        if file is not None:
            self.initialize_mutual_information_matrix(file)
        else:
            self.initialize_mutual_information_matrix()

        # islogical(fastAveraging): no Vienna, passar 1 (double) resulta em false
        if isinstance(fastAveraging, (bool, np.bool_)):
            self.fastAveraging = bool(fastAveraging)
        else:
            self.fastAveraging = False

    def average(self, sinrListToAverage, cqiList):
        """Calcula o SINR efetivo (MIESM).

        input:
            sinrListToAverage: [N]double SINRs em dB
            cqiList:           [nCQI]int valores de CQI (0..nCqi-1) para os quais promediar
        output:
            effectiveSinrdB:   [nCQI]double SINR efetivo em dB (mesmo formato de cqiList)
        """
        cqiArr = np.asarray(cqiList)
        cqiShape = cqiArr.shape
        cqiFlat = cqiArr.reshape(-1).astype(int)

        sinr = np.asarray(sinrListToAverage, dtype=float).reshape(-1, order='F')

        beta = np.asarray(self.cqiParameters.getBetaMIESMCalibration(cqiFlat), dtype=float).reshape(-1)
        betadB = 10.0 * np.log10(beta)

        modulationType = np.asarray(self.cqiParameters.getModulationType(cqiFlat)).reshape(-1).astype(int)

        # calibra o SINR para todos os CQIs: [N x nCQI]
        sinr = sinr[:, np.newaxis] - betadB[np.newaxis, :]

        if self.fastAveraging:
            # mapeia SINR para índices da sinrList (0-based)
            iSinr = np.round((sinr - self.sinrMin) / self.sinrResolution).astype(int)
            nSinr = len(self.sinrList)
            iSinr[iSinr > nSinr - 1] = nSinr - 1
            iSinr[iSinr < 0] = 0
            # lê os valores de MI (linha = tipo de modulação)
            rows = np.broadcast_to(modulationType[np.newaxis, :] - 1, iSinr.shape)
            mi = self.mutualInformationMatrix[rows, iSinr]
            miMean = np.mean(mi, axis=0)
            # índice para o mapeamento inverso
            iMi = np.round((miMean - self.miMin) / self.miResolution).astype(int)
            effectiveSinrdB = self.inverseSinrMatrix[modulationType - 1, iMi]
        else:
            effectiveSinrdB = np.zeros(len(cqiFlat))
            # limita ao intervalo de SINRs possíveis
            sinr = np.minimum(sinr, self.sinrList[-1])
            sinr = np.maximum(sinr, self.sinrList[0])
            for i in range(len(cqiFlat)):
                mi = _interp1(self.sinrList, self.mutualInformationMatrix[modulationType[i] - 1, :], sinr[:, i])
                miMean = np.mean(mi)
                effectiveSinrdB[i] = _interp1(self.miList, self.inverseSinrMatrix[modulationType[i] - 1, :], miMean)

        # recalibra o resultado
        return (effectiveSinrdB + betadB).reshape(cqiShape)

    def initialize_mutual_information_matrix(self, file=None):
        """Carrega (ou gera) as curvas de informação mútua.

        O arquivo deve conter a variável struct 'BICM_capacity_tables' com os campos
        m_j (ordem de modulação), SNR e I (MI correspondente).
        """
        if file is not None and os.path.isfile(file):
            from scipy.io import loadmat

            mat = loadmat(file, squeeze_me=True, struct_as_record=False)
            raw = np.atleast_1d(mat['BICM_capacity_tables']).reshape(-1)
            tables = []
            for t in raw:
                I = np.array(np.atleast_1d(t.I), dtype=float).reshape(-1)
                SNR = np.array(np.atleast_1d(t.SNR), dtype=float).reshape(-1)
                # primeiro e último valor de cada curva idealizados
                I[0] = 0.0
                I[-1] = np.ceil(I[-1])
                tables.append({'m_j': float(t.m_j), 'I': I, 'SNR': SNR})

            modulationOrderList = np.asarray(self.cqiParameters.getModulationOrder()).reshape(-1)
            modulationTypeList = np.asarray(self.cqiParameters.getModulationType()).reshape(-1)

            # lista de todos os esquemas de modulação possíveis
            modulationTypeList, i = np.unique(modulationTypeList, return_index=True)
            modulationOrderList = modulationOrderList[i]
            modulationTypeList = modulationTypeList.astype(int)

            modulationTypeRange = int(np.max(modulationTypeList))

            minSinr = float(np.min(tables[0]['SNR']))
            maxSinr = float(np.max(tables[0]['SNR']))
            self.sinrMin = minSinr
            # minSinr:sinrResolution:maxSinr
            nSteps = int(np.floor((maxSinr - minSinr) / self.sinrResolution + 1e-10)) + 1
            self.sinrList = minSinr + self.sinrResolution * np.arange(nSteps)

            # tabela de capacidade para CQI zero
            tables.append({'m_j': 0.0, 'I': np.array([0.0, 0.0]), 'SNR': np.array([minSinr, maxSinr])})
            m_j = np.array([t['m_j'] for t in tables])

            # MI para o mapeamento SINR -> MI
            self.mutualInformationMatrix = np.zeros((modulationTypeRange, len(self.sinrList)))
            for iModOrder in range(len(modulationOrderList)):
                iBICMTable = int(np.flatnonzero(m_j == modulationOrderList[iModOrder])[0])
                self.mutualInformationMatrix[modulationTypeList[iModOrder] - 1, :] = _interp1(
                    tables[iBICMTable]['SNR'], tables[iBICMTable]['I'], self.sinrList)

            # vetor de MI para o mapeamento MI -> SINR
            minimumMutualInformation = np.min(self.mutualInformationMatrix)
            maximumMutualInformation = np.max(self.mutualInformationMatrix)
            self.miList = np.linspace(minimumMutualInformation, maximumMutualInformation, len(self.sinrList))
            self.miResolution = self.miList[1] - self.miList[0]
            self.miMin = self.miList[0]

            # SINR para o mapeamento MI -> SINR
            self.inverseSinrMatrix = np.zeros((modulationTypeRange, len(self.sinrList)))
            for iModOrder in range(len(modulationOrderList)):
                row = modulationTypeList[iModOrder] - 1
                mi, i = np.unique(self.mutualInformationMatrix[row, :], return_index=True)
                inverseSinr = self.sinrList[i]
                if len(mi) > 1:
                    # NaN para miList > máximo da curva
                    self.inverseSinrMatrix[row, :] = _interp1(mi, inverseSinr, self.miList)

                    # garante que a MI máxima de cada curva esteja no intervalo de interpolação
                    maxMI = np.max(self.mutualInformationMatrix[row, :])
                    iMaxMI = int(np.flatnonzero(self.miList >= maxMI)[0])  # 0-based
                    self.inverseSinrMatrix[row, iMaxMI] = _interp1_extrap(
                        self.miList[:iMaxMI], self.inverseSinrMatrix[row, :iMaxMI], self.miList[iMaxMI])
                else:
                    # CQI=0: curva de MI constante zero -> mapeia para -inf
                    self.inverseSinrMatrix[row, :] = -np.inf
        else:
            # valores fictícios (como no Vienna, miMatrix não é atribuída a nenhuma propriedade)
            nModulationTypes = 3
            self.sinrList = np.arange(-10, 31, dtype=float)
            miMatrix = np.zeros((nModulationTypes, len(self.sinrList)))
            l = 2.0 ** np.arange(nModulationTypes)
            for iModType in range(nModulationTypes):
                miMatrix[iModType, :] = np.minimum(np.log2(1 + 10 ** (self.sinrList / 10)), l[iModType]) * \
                    ((np.sign(self.sinrList) * (1 - np.exp(-np.abs(self.sinrList) / 5)) + 1) / 2)

    def plot_mutual_information_matrix(self):
        """Plota as curvas de MI para todos os tipos de modulação."""
        import matplotlib.pyplot as plt

        plt.figure()
        plt.plot(self.sinrList, self.mutualInformationMatrix[1:, :].T, linewidth=1)
        plt.grid(True)
        plt.xlabel('SINR (dB)')
        plt.ylabel('Mutual Information (bit/s/Hz)')
        plt.xlim([self.sinrMin, np.max(self.sinrList)])
        plt.title('BICM Capacity for Various Modulation Orders')

        modulationNameList = list(self.cqiParameters.getModulationName())
        # unique(..., 'stable')
        seen = []
        for name in modulationNameList:
            if name not in seen:
                seen.append(name)
        plt.legend(seen[1:], loc='upper left')

    @staticmethod
    def example():
        """Exemplo do MIESM averager (equivalente ao MiesmAverager.example do Vienna)."""
        import matplotlib.pyplot as plt
        from parameters.parameters import Parameters
        from parameters.setting.cqi_parameter_type import CqiParameterType

        plt.close('all')
        params = Parameters()
        params.set_dependent_parameters()
        transmitParams = params.transmissionParameters['DL'] if isinstance(
            params.transmissionParameters, dict) else params.transmissionParameters.DL
        transmitParams.cqiParameterType = CqiParameterType.Cqi256QAM
        transmitParams.set_dependent_parameters(params)
        fastAveraging = False
        sinrAverager = MiesmAverager(
            transmitParams.cqiParameters,
            os.path.join('dataFiles', 'BICM_capacity_tables_20000_realizations.mat'),
            fastAveraging)

        sinrAverager.plot_mutual_information_matrix()

        cqi = np.arange(1, 16, 3)
        sinrList = np.arange(-5, 31, 2)

        effectiveSNR = sinrAverager.average(sinrList, cqi)
        print('SINR values to average:', sinrList)
        for c, s in zip(cqi, effectiveSNR):
            print('SNR_eff(CQI=%2i) = %.2f dB' % (c, s))
