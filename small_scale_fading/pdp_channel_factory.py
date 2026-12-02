"""Equivalente a smallScaleFading.PDPchannelFactory (Vienna 5G SL Simulator).

Gera um trace de canal baseado em PDP (Power Delay Profile) para uma
configuração de antenas. Baseado no LTE DL SL simulator (c) Josep Colom Ikuno,
Michal Simko, INTHFT.

Trace gerado (SimpleNamespace, salvo em .mat como struct ``Trace``):
    H:                 [nRX x nTXelements x nTimeSamples x traceLengthSlots x nFreqSamples] complexo
    nTXelements, nRX, channelModel, freqCarrier, bandwidthHz, userSpeed,
    correlatedFading, subcarrierSpacing, symbolTimes
"""
import os
import warnings
from types import SimpleNamespace

import numpy as np
import scipy.io

from parameters.constants import Constants
from parameters.setting.channel_model import ChannelModel

from ._stubs import dB_to
from ._utils import mrand, mrandn, mround


class PDPchannelFactory:
    def __init__(self, resourceGrid, thisAntennaConfig, Container):
        """Construtor.

        input:
            resourceGrid:      parameters.resource_grid.ResourceGrid
            thisAntennaConfig: small_scale_fading.TraceConfiguration
            Container:         small_scale_fading.PDPcontainer
        """
        # propriedades públicas
        self.Container = Container
        self.nTXelements = thisAntennaConfig.nTXelements
        self.nRX = thisAntennaConfig.nRX
        self.channelModel = thisAntennaConfig.channelModel
        self.freqCarrier = thisAntennaConfig.freqCarrierHz
        self.bandwidthHz = thisAntennaConfig.bandwidthHz
        self.numerology = thisAntennaConfig.numerology
        self.userSpeed = thisAntennaConfig.speedDoppler
        self.RosaZhengM = None
        self.nTimeSamples = 1
        self.nFreqSamples = None

        # propriedades privadas
        self.nLoopReals = 1000
        self.loopOffset = 0

        self.subcarrierSpacingHz = resourceGrid.subcarrierSpacingHz(self.numerology)
        self.fftSamplingInterval = int(round(
            self.Container.resourceGrid.nSubcarrierRb(self.numerology) / self.Container.nSampleRbFreq))
        self.nSubcarrierSlot = int(round(resourceGrid.nSubcarrierSlot(self.numerology)))

        self.nFFT = None
        if self.bandwidthHz == 15e6:
            if self.subcarrierSpacingHz == 15e3:
                self.nFFT = 1536
            elif self.subcarrierSpacingHz == 7.5e3:
                self.nFFT = 1536 * 2
        else:
            self.nFFT = int(2 ** np.ceil(np.log2(self.nSubcarrierSlot)))

        self.samplingFrequency = self.subcarrierSpacingHz * self.nFFT

        # perfil de potência-atraso
        PDPdB = self._get_PDPdB()
        powersW = dB_to(PDPdB[0, :])

        # número de amostras no tempo
        self.nTimeSamples = np.atleast_1d(self.Container.symbolTimes).size
        # número de amostras na frequência
        self.nFreqSamples = int(self.nSubcarrierSlot // self.fftSamplingInterval)

        # potência dos taps em escala linear normalizada para 1
        self.tapPowers = np.sqrt(powersW) / np.sqrt(np.sum(powersW))
        self.tapDelays = mround(PDPdB[1, :] * self.samplingFrequency).astype(int)
        # posições (0-based) dos taps distintos: MATLAB [1, find(diff(...)) + 1]
        self.tapPosition = np.concatenate(([0], np.nonzero(np.diff(self.tapDelays))[0] + 1))
        self.nTaps = len(self.tapPosition)
        self.nTotReals = self.nLoopReals * self.nTimeSamples

        # soma os taps que se fundem (soma de potência): vizinho mais próximo
        # tapPowersUsed é indexado pelo atraso (0-based: índice = atraso)
        self.tapPowersUsed = np.zeros(int(np.max(self.tapDelays + 1)))
        for tapIdx in np.unique(self.tapDelays):
            tapsToSum = self.tapDelays == tapIdx
            self.tapPowersUsed[tapIdx] = np.sqrt(np.sum(self.tapPowers[tapsToSum] ** 2))

    def generate_channel_matrix(self, filename):
        """Gera e salva o trace para a configuração de antenas.

        NOTE: cada canal MIMO é normalizado para potência média unitária.

        output:
            Trace: SimpleNamespace (ver docstring do módulo)
        """
        if self.Container.verbosityLevel >= 1:
            print('Generating UE fast fading and saving to %s' % filename)
            print('Generating %dx%d channel trace of length %3.2fslots' % (
                self.nTXelements, self.nRX, self.Container.traceLengthSlots))

        traceH0 = self._generate_FFtrace()

        # canal AWGN
        if self.channelModel == ChannelModel.AWGN:
            traceH0 = np.ones(traceH0.shape, dtype=complex)

        Trace = SimpleNamespace()
        Trace.H = traceH0
        Trace.nRX = self.nRX
        Trace.nTXelements = self.nTXelements
        Trace.freqCarrier = self.freqCarrier
        Trace.bandwidthHz = self.bandwidthHz
        Trace.channelModel = self.channelModel
        Trace.userSpeed = self.userSpeed
        Trace.correlatedFading = self.Container.correlatedFading
        Trace.subcarrierSpacing = self.subcarrierSpacingHz
        Trace.symbolTimes = self.Container.symbolTimes

        # salva o trace
        try:
            if os.path.exists(filename) and self.Container.verbosityLevel >= 1:
                print('The cache file already exists and is overwritten.')
            folder = os.path.dirname(filename)
            if folder:
                os.makedirs(folder, exist_ok=True)  # MATLAB exige pasta existente
            save_trace(filename, Trace)
        except Exception as err:  # noqa: BLE001
            print('Channel trace could not be saved. (%s).' % err)

        return Trace

    # ------------------------------------------------------------------
    # inicialização de parâmetros
    def _get_PDPdB(self):
        """Retorna PDPdB [2 x nTaps]: linha 0 potência média (dB), linha 1 atraso (s)."""
        cm = self.channelModel
        if cm == ChannelModel.PedA:
            PDPdB = np.array([[0, -9.7, -19.2, -22.8],
                              np.array([0, 110, 190, 410]) * 1e-9])
        elif cm == ChannelModel.PedB:
            PDPdB = np.array([[0, -0.9, -4.9, -8, -7.8, -23.9],
                              np.array([0, 200, 800, 1200, 2300, 3700]) * 1e-9])
        elif cm == ChannelModel.extPedB:
            # ITU-T extended PedestrianB (Soerensen, Mogensen, Frederiksen)
            PDPdB = np.array([[0, -0.1, -3.7, -3.0, -0.9, -2.5, -5.0, -4.8, -20.9],
                              np.array([0, 30, 120, 200, 260, 800, 1200, 2300, 3700]) * 1e-9])
        elif cm == ChannelModel.VehA:
            PDPdB = np.array([[0, -1, -9, -10, -15, -20],
                              np.array([0, 310, 710, 1090, 1730, 2510]) * 1e-9])
        elif cm == ChannelModel.VehB:
            PDPdB = np.array([[-2.5, 0, -12.8, -10, -25.2, -16],
                              np.array([0, 300, 8900, 12900, 17100, 20000]) * 1e-9])
        elif cm == ChannelModel.TU:
            PDPdB = np.array([
                [-5.7000, -7.6000, -10.1000, -10.2000, -10.2000,
                 -11.5000, -13.4000, -16.3000, -16.9000, -17.1000,
                 -17.4000, -19.0000, -19.0000, -19.8000, -21.5000,
                 -21.6000, -22.1000, -22.6000, -23.5000, -24.3000],
                [0, 0.2170, 0.5120, 0.5140, 0.5170,
                 0.6740, 0.8820, 1.2300, 1.2870, 1.3110,
                 1.3490, 1.5330, 1.5350, 1.6220, 1.8180,
                 1.8360, 1.8840, 1.9430, 2.0480, 2.1400]])
            PDPdB[1, :] = PDPdB[1, :] * 1e-6
        elif cm == ChannelModel.RA:
            PDPdB = np.array([
                [-5.2000, -6.4000, -8.4000, -9.3000, -10.0000,
                 -13.1000, -15.3000, -18.5000, -20.4000, -22.4000],
                [0, 0.0420, 0.1010, 0.1290, 0.1490,
                 0.2450, 0.3120, 0.4100, 0.4690, 0.5280]])
            PDPdB[1, :] = PDPdB[1, :] * 1e-6
        elif cm == ChannelModel.HT:
            PDPdB = np.array([
                [-3.6000, -8.9000, -10.2000, -11.5000, -11.8000,
                 -12.7000, -13.0000, -16.2000, -17.3000, -17.700,
                 -17.6000, -22.7000, -24.1000, -25.8000, -25.8000,
                 -26.2000, -29.0000, -29.9000, -30.0000, -30.7000],
                [0, 0.3560, 0.4410, 0.5280, 0.5460,
                 0.6090, 0.6250, 0.8420, 0.9160, 0.9410,
                 15.0000, 16.1720, 16.4920, 16.8760, 16.8820,
                 16.9780, 17.6150, 17.827, 17.8490, 18.0160]])
            PDPdB[1, :] = PDPdB[1, :] * 1e-6
        elif cm in (ChannelModel.Rayleigh, ChannelModel.AWGN):
            # AWGN é tratado como Rayleigh aqui; depois é substituído por canal de uns
            PDPdB = np.array([[0.0], [0.0]])
        else:
            warnings.warn('The channel model %s is not implemented.' % cm)
            # no MATLAB a saída fica indefinida -> erro
            raise ValueError('The channel model %s is not implemented.' % cm)
        return np.asarray(PDPdB, dtype=float)

    # ------------------------------------------------------------------
    # cálculo do trace
    def _compute_rosa_zheng_X(self):
        """X para desvanecimento correlacionado (Zheng & Xiao, IEEE TCOM 2003).

        output:
            X: [nRX x nTXelements x nTotReals x nTaps] complexo
        """
        # máxima frequência Doppler em rad/s
        w_d = 2 * np.pi * self.userSpeed * self.freqCarrier / Constants.SPEED_OF_LIGHT()

        self.RosaZhengM = 15
        M = self.RosaZhengM
        nRX, nTX, nTaps = self.nRX, self.nTXelements, self.nTaps

        # pesos aleatórios (constantes ao longo de nTotReals -> eixo 2 singleton,
        # equivalente ao repmat do MATLAB)
        psi_n = mrand(nRX, nTX, nTaps, M)[:, :, None, :, :]
        phi = mrand(nRX, nTX, nTaps, M)[:, :, None, :, :]
        theta = np.repeat(mrand(nRX, nTX, nTaps, 1), M, axis=3)[:, :, None, :, :]

        # matriz de tempo [nTotReals x nTaps]
        symbolTimes = np.atleast_1d(np.asarray(self.Container.symbolTimes, dtype=float)).ravel()
        timeiHelp = self.tapDelays[self.tapPosition] / self.samplingFrequency  # [nTaps]
        # índice de realização r = iLoop*nTimeSamples + iTime (tempo varia mais rápido)
        slotTimes = (np.tile(symbolTimes, self.nLoopReals)
                     + np.repeat(np.arange(self.nLoopReals) + self.loopOffset, self.nTimeSamples))
        timei = timeiHelp[None, :] + slotTimes[:, None] * self.Container.slotDuration  # [nTotReals x nTaps]
        timei = timei[None, None, :, :, None]

        psi_n = (psi_n * 2 - 1) * np.pi
        phi = (phi * 2 - 1) * np.pi
        theta = (theta * 2 - 1) * np.pi

        PImat = (np.arange(1, M + 1) * 2 * np.pi).reshape(1, 1, 1, 1, M)
        alpha_n = (PImat - np.pi + theta) / (4 * M)

        arg = w_d * timei * np.cos(alpha_n) + phi
        X_c = np.cos(psi_n) * np.cos(arg)
        X_s = np.sin(psi_n) * np.cos(arg)
        X = 2 / np.sqrt(2 * M) * np.sum(X_c + 1j * X_s, axis=4)
        return X

    def _get_Hfft(self):
        """Gera coeficientes de fast fading de um laço.

        output:
            Hfft: [nRX x nTXelements x nTimeSamples x nLoopReals x nFreqSamples] complexo
        """
        nRX, nTX = self.nRX, self.nTXelements
        if self.Container.correlatedFading:
            X = self._compute_rosa_zheng_X()
        else:
            X = (mrandn(nRX, nTX, self.nTotReals, self.nTaps)
                 + 1j * mrandn(nRX, nTX, self.nTotReals, self.nTaps)) / np.sqrt(2)

        # tapPowersUsed(unique(tapDelays+1)) -> índice 0-based = atraso
        weights = self.tapPowersUsed[np.unique(self.tapDelays)]  # [nTaps]
        weightMatrix = weights.reshape(1, 1, 1, -1)

        nDelay = int(self.tapDelays[-1]) + 1
        Htemp = np.zeros((nRX, nTX, self.nTotReals, nDelay), dtype=complex)
        Htemp[:, :, :, self.tapDelays[self.tapPosition]] = X * weightMatrix

        # reshape column-major: nTotReals -> (nTimeSamples, nLoopReals)
        H = np.reshape(Htemp, (nRX, nTX, self.nTimeSamples, self.nLoopReals, nDelay), order='F')

        # FFT e seleção de subportadoras
        HfftLarge = np.fft.fft(H, n=self.nFFT, axis=4)
        half = self.nSubcarrierSlot // 2
        idx = np.concatenate((np.arange(self.nFFT - half, self.nFFT), np.arange(1, half + 1)))
        Hfftfull = HfftLarge[:, :, :, :, idx]
        Hfft = Hfftfull[:, :, :, :, ::self.fftSamplingInterval]
        return Hfft

    def _generate_FFtrace(self):
        """Gera o trace de fast fading em blocos de nLoopReals slots.

        output:
            pregenHtrace: [nRX x nTXelements x nTimeSamples x traceLengthSlots x nFreqSamples] complexo
        """
        traceLengthSlots = int(self.Container.traceLengthSlots)
        simSegmentation = [self.nLoopReals] * (traceLengthSlots // self.nLoopReals)
        remanent = traceLengthSlots % self.nLoopReals
        if remanent > 0:
            simSegmentation.append(remanent)

        nLoops = len(simSegmentation)
        beginPos = np.zeros(nLoops, dtype=int)  # 0-based
        endPos = np.zeros(nLoops, dtype=int)    # exclusivo
        beginPos[0] = 0
        endPos[0] = simSegmentation[0]
        for iLoop in range(1, nLoops):
            beginPos[iLoop] = endPos[iLoop - 1]
            endPos[iLoop] = endPos[iLoop - 1] + simSegmentation[iLoop]

        iPrint = np.unique(np.floor(np.linspace(1, nLoops, 10)).astype(int))  # 1-based como no MATLAB
        iCurrent = 0
        pregenHtrace = np.zeros((self.nRX, self.nTXelements, self.nTimeSamples,
                                 traceLengthSlots, self.nFreqSamples), dtype=complex)
        for loopIdx in range(nLoops):
            if (iCurrent < len(iPrint) and loopIdx + 1 == iPrint[iCurrent]
                    and self.Container.verbosityLevel >= 1):
                percentage = (loopIdx + 1) / nLoops * 100
                print('%3.2f%% ' % percentage, end='')
                iCurrent += 1
            nSamples = endPos[loopIdx] - beginPos[loopIdx]
            self.loopOffset = beginPos[loopIdx]  # = beginPos(MATLAB) - 1
            Hfft = self._get_Hfft()
            pregenHtrace[:, :, :, beginPos[loopIdx]:endPos[loopIdx], :] = Hfft[:, :, :, :nSamples, :]
        if self.Container.verbosityLevel >= 1:
            print('')
        return pregenHtrace


# ----------------------------------------------------------------------
# E/S de traces (.mat) -- equivalente a save(filename, 'Trace') / load
_TRACE_FIELDS = ('H', 'nRX', 'nTXelements', 'freqCarrier', 'bandwidthHz', 'channelModel',
                 'userSpeed', 'correlatedFading', 'subcarrierSpacing', 'symbolTimes')


def save_trace(filename, Trace):
    """Salva o trace como struct ``Trace`` num .mat (compatível com MATLAB)."""
    d = {}
    for f in _TRACE_FIELDS:
        v = getattr(Trace, f)
        if f == 'channelModel':
            v = float(int(v))
        elif f == 'correlatedFading':
            v = bool(v)
        d[f] = v
    scipy.io.savemat(filename, {'Trace': d}, do_compression=False)


def load_trace(filename):
    """Carrega a struct ``Trace`` de um .mat (gerado pelo Python ou pelo MATLAB)."""
    loaded = scipy.io.loadmat(filename, squeeze_me=False, struct_as_record=False)
    t = loaded['Trace']
    if isinstance(t, np.ndarray):
        t = t[0, 0]
    Trace = SimpleNamespace()
    for f in _TRACE_FIELDS:
        v = getattr(t, f)
        if f == 'H':
            H = np.asarray(v)
            # MATLAB remove dimensões singleton finais
            while H.ndim < 5:
                H = H[..., np.newaxis]
            Trace.H = H
        elif f == 'symbolTimes':
            Trace.symbolTimes = np.asarray(v, dtype=float).ravel()
            if Trace.symbolTimes.size == 1:
                Trace.symbolTimes = float(Trace.symbolTimes[0])
        else:
            arr = np.asarray(v).ravel()
            val = arr[0] if arr.size else None
            if f in ('nRX', 'nTXelements', 'channelModel'):
                val = int(val)
            elif f == 'correlatedFading':
                val = bool(val)
            else:
                val = float(val)
            setattr(Trace, f, val)
    try:
        Trace.channelModel = ChannelModel(Trace.channelModel)
    except ValueError:
        pass
    return Trace
