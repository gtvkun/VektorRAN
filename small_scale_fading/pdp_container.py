"""Equivalente a smallScaleFading.PDPcontainer (Vienna 5G SL Simulator).

Gerencia os traces PDP de todos os enlaces de um chunk: gera e salva (ou
verifica que já existem) os traces de todas as configurações de antena
possíveis numa simulação e os lê a cada slot.

Arquivos de trace: ``<pregenFFfileName><hash>.mat`` (padrão
``dataFiles/channelTraces/``), caminho relativo ao diretório de trabalho,
que deve ser a raiz do VektorRAN (equivalente à raiz do Vienna).
"""
import os
from types import SimpleNamespace

import numpy as np

from ._stubs import data_hash
from ._utils import as_list, mround
from .pdp_channel_factory import PDPchannelFactory, load_trace
from .trace_configuration import TraceConfiguration




class PDPcontainer:
    def __init__(self):
        # traces necessários no slot atual
        # MATLAB: cell [max(nRX) x max(nTXelements) x max(carrierNo) x max(channelModel) x max(numerology)+1]
        # Python: dict com chave (nRX, nTXelements, carrierNo, channelModel, numerology)
        # (a numerologia é a própria numerologia, sem o +1 do MATLAB)
        self.PDPtraces = {}

        # posição inicial no trace [max(antenna id)+1 x max(user id)+1], valores 0-based
        self.startPosition = None

        # configurações de antena (lista de TraceConfiguration)
        self.antennaConfigs = [TraceConfiguration()]

        # parâmetros constantes na simulação
        self.correlatedFading = True
        self.symbolTimes = 0
        self.traceLengthSlots = 1000
        self.slotDuration = 1e-3
        self.nSampleRbFreq = 1
        self.resourceGrid = None

        # implementação
        self.verbosityLevel = 1
        self.pregenFFfileName = 'dataFiles/channelTraces/'
        self.regenerateChannelTrace = None

    # ------------------------------------------------------------------
    # métodos privados
    def _load_trace(self, thisAntConf):
        """Carrega o trace da configuração de antena dada."""
        filename = self.get_filename(thisAntConf)
        if self.verbosityLevel >= 1:
            print('Loading UE fast fading from %s. ' % filename)
        Trace = None
        try:
            Trace = load_trace(filename)
        except Exception as err:  # noqa: BLE001
            print('Channel trace could not be loaded.(%s).' % err)
        return Trace

    def _set_antenna_configs(self, AntennaArray, UserArray):
        """Extrai todas as combinações channelModel-nTXelements-nRX-portadora-
        numerologia-velocidade que podem ocorrer na simulação."""
        userParams, userNumerologies = self._get_user_parameters(UserArray)
        antennaParams, antennaNumerologies = self._get_antenna_parameters(AntennaArray)
        numerologies = np.unique(np.concatenate((userNumerologies, antennaNumerologies)))
        nUserParam = userParams.shape[0]
        nAntennaParam = antennaParams.shape[0]
        nNumerology = numerologies.shape[0]

        antConfMatrix = np.zeros((nUserParam * nAntennaParam, 8))
        antConfMatrix[:, 0:4] = np.tile(antennaParams, (nUserParam, 1))
        antConfMatrix[:, 4:7] = np.repeat(userParams, nAntennaParam, axis=0)

        # remove duplicatas (unique 'rows' do MATLAB também ordena)
        antConfMatrix = np.unique(antConfMatrix, axis=0)

        # replica para todas as numerologias
        nConfigurations = antConfMatrix.shape[0]
        numerologies = np.repeat(numerologies, nConfigurations)
        antConfMatrix = np.tile(antConfMatrix, (nNumerology, 1))
        antConfMatrix[:, 7] = numerologies

        self.antennaConfigs = TraceConfiguration.set_trace_array(antConfMatrix)

    @staticmethod
    def _get_user_parameters(UserArray):
        """Retorna userParams [nConfigs x 3] (nRX, channelModel, speed) e numerologias."""
        users = as_list(UserArray)
        nUser = len(users)
        userParams = np.zeros((nUser, 3))
        userNumerologies = np.zeros(nUser)
        userParams[:, 0] = [u.nRX for u in users]
        userParams[:, 1] = [int(u.channelModel) for u in users]
        userParams[:, 2] = [u.speed for u in users]
        userNumerologies[:] = [u.numerology for u in users]
        userParams = np.unique(userParams, axis=0)
        userNumerologies = np.unique(userNumerologies)
        return userParams, userNumerologies

    @staticmethod
    def _get_antenna_parameters(AntennaArray):
        """Retorna antennaParams [nCarrier x 4] (nTXelements, fc GHz, banda MHz, carrierNo)
        e numerologias das antenas."""
        antennas = as_list(AntennaArray)
        nAnt = len(antennas)
        nCC = max(a.nCC for a in antennas)

        antennaParams = np.zeros((nAnt * nCC, 4))
        antennaNumerologies = np.zeros(nAnt * nCC)  # entradas não usadas ficam 0 (como no MATLAB)

        for iAnt, ant in enumerate(antennas):
            usedCCs = as_list(ant.usedCCs)
            for iCC in range(ant.nCC):
                iConfig = iAnt * nCC + iCC
                antennaParams[iConfig, 0] = ant.nTXelements
                antennaParams[iConfig, 1] = usedCCs[iCC].centerFrequencyGHz
                antennaParams[iConfig, 2] = usedCCs[iCC].bandwidthHz * 1e-6
                antennaParams[iConfig, 3] = usedCCs[iCC].carrierNo
                antennaNumerologies[iConfig] = ant.numerology

        antennaParams = antennaParams[antennaParams[:, 0] != 0, :]
        antennaParams = np.unique(antennaParams, axis=0)
        antennaNumerologies = np.unique(antennaNumerologies)
        return antennaParams, antennaNumerologies

    # ------------------------------------------------------------------
    # métodos públicos
    def set_PDPcontainer(self, Parameters, resourceGrid):
        """Define os parâmetros constantes na simulação e a grade de recursos."""
        ssp = Parameters.smallScaleParameters
        self.traceLengthSlots = ssp.traceLengthSlots
        self.slotDuration = Parameters.time.slotDuration
        self.resourceGrid = resourceGrid

        self.correlatedFading = ssp.correlatedFading

        if not _isempty(ssp.symbolTimes):
            self.symbolTimes = ssp.symbolTimes
        if not _isempty(ssp.nSampleRbFreq):
            self.nSampleRbFreq = ssp.nSampleRbFreq
        if not _isempty(ssp.pregenFFfileName):
            self.pregenFFfileName = ssp.pregenFFfileName

        self.regenerateChannelTrace = ssp.regenerateChannelTrace

        if not _isempty(ssp.verbosityLevel):
            self.verbosityLevel = ssp.verbosityLevel

    def generate_traces(self, AntennaArray, UserArray):
        """Gera e salva os traces de todas as configurações que ainda não
        existem (ou todas, se regenerateChannelTrace)."""
        self._set_antenna_configs(AntennaArray, UserArray)
        for iAntConf in self.antennaConfigs:
            filename = self.get_filename(iAntConf)
            if self.regenerateChannelTrace or not os.path.exists(filename):
                ChannelFactory = PDPchannelFactory(self.resourceGrid, iAntConf, self)
                ChannelFactory.generate_channel_matrix(filename)

    def load_channel_traces(self, AntennaArray, UserArray):
        """Carrega todos os traces usuário-antena necessários em PDPtraces."""
        self._set_antenna_configs(AntennaArray, UserArray)

        self.PDPtraces = {}

        antennas = as_list(AntennaArray)
        users = as_list(UserArray)
        # ids 0-based: tamanho max(id)+1; posição inicial 0-based em [0, traceLengthSlots-1]
        maxAntId = max(a.id for a in antennas)
        maxUserId = max(u.id for u in users)
        self.startPosition = np.floor(
            np.random.rand(maxAntId + 1, maxUserId + 1) * self.traceLengthSlots).astype(int)

        for iAntConf in self.antennaConfigs:
            key = (iAntConf.nRX, iAntConf.nTXelements, iAntConf.carrierNo,
                   iAntConf.channelModel, iAntConf.numerology)
            self.PDPtraces[key] = self._load_trace(iAntConf)

    def get_H(self, Receiver, Transmitter, iSlot, iCarrier, channelModel):
        """Retorna o desvanecimento de pequena escala do enlace no slot atual.

        input:
            iSlot: índice do slot atual (0-based)
        output:
            H: [nRX x nTXelements x len(symbolTimes) x nSampleRbFreq] complexo
        """
        channelTrace = self.PDPtraces[(Receiver.nRX, Transmitter.nTXelements, iCarrier,
                                       int(channelModel), Receiver.numerology)]
        # MATLAB (1-based): pos = iSlot + start; se pos > L: pos = mod(pos, L) + 1
        # 0-based equivalente: pos0 = iSlot0 + start0 + 1; se pos0 >= L: pos0 = mod(pos0 + 1, L)
        tracePosition = iSlot + self.startPosition[Transmitter.id, Receiver.id] + 1
        if tracePosition >= self.traceLengthSlots:
            tracePosition = (tracePosition + 1) % self.traceLengthSlots

        # remove a dimensão singleton da posição no trace
        H = channelTrace.H[:, :, :, tracePosition, :]
        return H

    def get_channel_for_all_antennas(self, Receiver, Transmitters, iSlot):
        """Canais de todos os enlaces para o LQM.

        output:
            lista [nAnt] de SimpleNamespace(H=[nRX x nTXelements x len(symbolTimes) x nSampleRbFreq])
        """
        Transmitters = as_list(Transmitters)
        Carrier = as_list(Transmitters[0].usedCCs)[0]
        smallScaleFading = []
        for tx in Transmitters:
            smallScaleFading.append(SimpleNamespace(
                H=self.get_H(Receiver, tx, iSlot, Carrier.carrierNo, int(Receiver.channelModel))))
        return smallScaleFading

    def get_filename(self, AntennaConfig):
        """Nome do arquivo do trace: hash SHA-1 dos parâmetros + '.mat'.

        NOTE: o hash vem do stub de tools.DataHash e não coincide com o do MATLAB.
        """
        s = {}
        s['nTXelements'] = float(mround(AntennaConfig.nTXelements, 0))
        s['nRX'] = float(mround(AntennaConfig.nRX, 0))
        s['channelModel'] = float(mround(float(AntennaConfig.channelModel), 0))
        s['freqCarrierGHz'] = float(mround(AntennaConfig.freqCarrierHz * 1e-9, 3))
        s['bandwidthMHz'] = float(mround(AntennaConfig.bandwidthHz * 1e-6, 3))
        s['userSpeed'] = float(mround(AntennaConfig.speedDoppler, 4))
        s['numerology'] = float(mround(AntennaConfig.numerology, 0))
        s['symbolTimes'] = mround(np.atleast_1d(self.symbolTimes), 4)
        s['correlatedFading'] = float(mround(float(self.correlatedFading), 0))
        s['subcarrierSpacing'] = float(self.resourceGrid.subcarrierSpacingHz_base)
        s['nSampleRbFreq'] = float(mround(self.nSampleRbFreq, 1))
        s['traceLengthSlots'] = float(mround(self.traceLengthSlots, 1))
        s['slotDuration'] = float(mround(self.slotDuration, 4))
        s['nRBFreq'] = float(self.resourceGrid.nRBFreq)

        h = data_hash(s, {'Format': 'hex', 'Method': 'SHA-1'})
        return self.pregenFFfileName + h + '.mat'

    def plot_channel_trace(self, nRX, nTX, channelModel, numerology, iRBFreq):
        """Plota módulo e fase de cada coeficiente do trace.

        input:
            numerology: numerologia (no MATLAB o argumento era o índice 1-based
                        na célula, isto é, numerologia+1; aqui é a própria numerologia)
            iRBFreq:    índice do bloco de recursos (0-based)
        """
        import matplotlib.pyplot as plt

        H = self.PDPtraces[(nRX, nTX, 1, int(channelModel), numerology)].H
        slots = np.arange(1, self.traceLengthSlots + 1)
        for iRX in range(1, nRX + 1):
            for iTX in range(1, nTX + 1):
                iPlot = (iRX - 1) * 2 + (iTX + iRX - 2) * 2 + 1
                plt.subplot(2 * nRX, nTX, iPlot)
                plt.plot(slots, np.abs(H[iRX - 1, iTX - 1, 0, :, iRBFreq]))
                plt.xlabel('slot index')
                plt.ylabel('|H_{%i%i}|' % (iRX, iTX))
                plt.grid(True)
                plt.subplot(2 * nRX, nTX, iPlot + 1)
                plt.plot(slots, np.angle(H[iRX - 1, iTX - 1, 0, :, iRBFreq]))
                plt.xlabel('slot index')
                plt.ylim([-np.pi, np.pi])
                plt.yticks([-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi],
                           [r'$\pi$', r'$\pi/2$', '0', r'$\pi/2$', r'$\pi$'])  # rótulos como no Vienna
                plt.ylabel('arg(H_{%i%i})' % (iRX, iTX))
                plt.grid(True)
        plt.suptitle('Channel Trace')

    @staticmethod
    def setup_container(Parameters, BSs, UEs):
        """Cria rapidamente um container de traces para a constelação dada."""
        Container = PDPcontainer()
        Container.set_PDPcontainer(Parameters, Parameters.transmissionParameters.DL.resourceGrid)
        antennas = []
        for bs in as_list(BSs):
            antennas.extend(as_list(bs.antennaList))
        Container.generate_traces(antennas, UEs)
        Container.load_channel_traces(antennas, UEs)
        return Container


def _isempty(x):
    if x is None:
        return True
    if isinstance(x, str):
        return len(x) == 0
    try:
        return np.size(x) == 0
    except Exception:  # noqa: BLE001
        return False
