"""Equivalente a smallScaleFading.QuadrigaContainer (Vienna 5G SL Simulator).

Geração da matriz de canal com o modelo Quadriga.

ATENÇÃO: o Quadriga é uma biblioteca MATLAB externa (pasta ``quadriga_src``)
sem equivalente Python. As classes ``qd_layout``, ``qd_arrayant`` e
``qd_track`` são stubs que levantam NotImplementedError; o porte abaixo
preserva a lógica do Vienna para quando houver uma interface Python.
"""
import os
from types import SimpleNamespace

import numpy as np

from ._stubs import Scenario, qd_arrayant, qd_layout, qd_track
from ._utils import as_list, flatten_antennas, mround


class QuadrigaContainer:
    def __init__(self, chunkConfig):
        """Define parâmetros do Quadriga e cria o layout com os elementos de rede."""
        self.layout = None
        # [nRX x nTXelements x nTimeSamples x nFreqSamples x nUser x nBasestation] complexo
        self.channel = None
        self.fftSamplingInterval = None
        self.bandwidthHz = None
        self.centerFrequencyGHz = None
        self.subcarrierSpacing = None
        # protegidas
        self.sizeRbFreqHz = None
        self.nRBFreq = None
        self.nSubcarrierSlot = None
        self.nFFT = None
        self.fs = None

        self._create_layout(chunkConfig)

    def calculate_channel_matrix(self):
        # cria um channel builder (formato nScenarios x 1); split_tx = 0 cria um
        # único builder para todas as BSs (necessário para consistência espacial)
        cb = self.layout.init_builder(1, 0)
        cb = as_list(cb)[0]  # considera apenas o primeiro cenário

        # desativa tudo exceto o desvanecimento de pequena escala
        cb.scenpar.SF_sigma = 0  # sem shadow fading
        cb.scenpar.KF_mu = 0     # fator K de 0 dB
        cb.scenpar.KF_sigma = 0  # sem variação do fator K
        cb.plpar = []            # sem perda de percurso macroscópica

        cb.gen_parameters()
        tempChannel = cb.get_channels()
        tempChannelMerged = as_list(tempChannel.merge([], 0))
        del tempChannel

        # reorganiza em [no_rx x no_tx] (column-major como no MATLAB)
        no_rx, no_tx = self.layout.no_rx, self.layout.no_tx
        tempChannelPerUserAndBS = np.empty(len(tempChannelMerged), dtype=object)
        tempChannelPerUserAndBS[:] = tempChannelMerged
        tempChannelPerUserAndBS = np.reshape(tempChannelPerUserAndBS, (no_rx, no_tx), order='F')
        coeffSize = np.shape(tempChannelPerUserAndBS[0, 0].coeff)

        for jj in range(no_rx):
            for kk in range(no_tx):
                temp_coeff = np.asarray(tempChannelPerUserAndBS[jj, kk].coeff)
                if temp_coeff.ndim < 4:
                    temp_coeff = temp_coeff.reshape(temp_coeff.shape + (1,) * (4 - temp_coeff.ndim))
                delay = np.asarray(tempChannelPerUserAndBS[jj, kk].delay)
                for ll in range(coeffSize[0]):      # antenas RX
                    for mm in range(coeffSize[1]):  # antenas TX
                        temp_delay = np.ravel(delay[ll, mm, :, 0] if delay.ndim >= 4 else delay[ll, mm, :])
                        temp_delay = mround(temp_delay * self.fs).astype(int)

                        nTapsOut = int(np.max(temp_delay)) + 1
                        nSnap = temp_coeff.shape[3]
                        channel_out = np.zeros((1, 1, nTapsOut, nSnap), dtype=complex)
                        for tap_i in range(nTapsOut):
                            tap_positions = np.nonzero(temp_delay == tap_i)[0]
                            if tap_positions.size > 0:
                                channel_out[:, :, tap_i, :] = np.sum(temp_coeff[ll, mm, tap_positions, :], axis=0)

                        # -> [1 x 1 x nSnap x nTaps], insere singleton -> [1 x 1 x 1 x nSnap x nTaps]
                        channel_out = np.transpose(channel_out, (0, 1, 3, 2))[:, :, None, :, :]
                        channel_out_Rb = self._get_Rb_trace(channel_out)
                        out = channel_out_Rb[0, 0, 0, :, :]  # [nSnap x nFreq]
                        if self.channel is None:
                            self.channel = np.zeros((coeffSize[0], coeffSize[1]) + out.shape + (no_rx, no_tx),
                                                    dtype=complex)
                        self.channel[ll, mm, :, :, jj, kk] = out

    def get_channel_for_all_antennas(self, Receiver, Transmitters, iSlot):
        """Canais de todos os enlaces para o LQM.

        input:
            iSlot: índice do slot (0-based)
        output:
            lista [nAnt] de SimpleNamespace(H=[nRX x nTXelements x 1 x nFreqSamples])
        """
        Transmitters = as_list(Transmitters)
        return [SimpleNamespace(H=self.channel[:, :, iSlot:iSlot + 1, :, Receiver.id, iTransmitter])
                for iTransmitter in range(len(Transmitters))]

    # ------------------------------------------------------------------
    def _create_layout(self, chunkConfig):
        users = as_list(chunkConfig.userList)
        if any(u.nRX > 1 for u in users):
            raise ValueError('Quadriga Interface only supports users with nRX = 1 for now.')

        params = chunkConfig.params

        self.centerFrequencyGHz = params.carrierDL.centerFrequencyGHz
        self.bandwidthHz = params.transmissionParameters.DL.bandwidthHz

        tempBsAntennaList = flatten_antennas(chunkConfig.baseStationList)
        numerology = np.unique([a.numerology for a in tempBsAntennaList])
        num0 = int(numerology[0])  # assume numerologia única
        rg = params.transmissionParameters.DL.resourceGrid
        self.subcarrierSpacing = rg.subcarrierSpacingHz(num0)
        self.nSubcarrierSlot = int(round(rg.nSubcarrierSlot(num0)))
        self.sizeRbFreqHz = rg.sizeRbFreqHz
        self.nRBFreq = rg.nRBFreq
        self.fftSamplingInterval = int(round(rg.nSubcarrierRb(num0) / params.smallScaleParameters.nSampleRbFreq))

        self._set_properties()

        # cria o layout Quadriga
        l = qd_layout()

        l.simpar.center_frequency = params.carrierDL.centerFrequencyGHz
        l.simpar.show_progress_bars = False
        l.simpar.use_3GPP_baseline = params.channelModelParameters.enable3gppPreset

        bsList = as_list(chunkConfig.baseStationList)
        tx_position = np.zeros((3, len(bsList)))
        tx_array = []
        for bb, bs in enumerate(bsList):
            arr, pos = self._create_quadriga_antenna_object(as_list(bs.antennaList)[0])
            tx_array.append(arr)
            tx_position[:, bb] = pos

        l.tx_position = tx_position
        l.tx_array = tx_array

        # trajetórias dos usuários
        l.rx_track = []
        for uu, user in enumerate(users):
            pl = np.asarray(user.positionList, dtype=float)
            t = qd_track()
            t.initial_position = pl[:, 0]
            t.positions = pl - pl[:, [0]]  # relativo à posição inicial
            t.name = 'track%d' % (uu + 1)  # nome único por trajetória
            l.rx_track.append(t.copy() if hasattr(t, 'copy') else t)

        # cenário -> terminologia Quadriga
        scen = params.channelModelParameters.scenario
        if int(scen) == Scenario.UMi:
            scen_name = '3GPP_38.901_UMi_LOS'
        else:
            raise ValueError('No Quadriga equivalent for the scenario %s has been implemented yet' % scen)
        l.set_scenario(scen_name)
        self.layout = l

    def _set_properties(self):
        """Define nFFT e fs."""
        if self.bandwidthHz == 15e6:
            if self.subcarrierSpacing == 15e3:
                self.nFFT = 1536
            elif self.subcarrierSpacing == 7.5e3:
                self.nFFT = 1536 * 2
        else:
            self.nFFT = int(2 ** np.ceil(np.log2(self.nSubcarrierSlot)))
        self.fs = self.subcarrierSpacing * self.nFFT

    def _create_quadriga_antenna_object(self, antennaList):
        """Cria um qd_arrayant conforme a configuração de antena da BS."""
        if type(antennaList).__name__ == 'AntennaArray':
            antennaArray = qd_arrayant('omni')
            antennaArray.no_elements = antennaList.nTXelements

            antennaArray.center_frequency = self.centerFrequencyGHz * 1e9
            lam = 299792458 / antennaArray.center_frequency

            nV, nH, nPV, nPH = int(antennaList.nV), int(antennaList.nH), int(antennaList.nPV), int(antennaList.nPH)
            dV, dH, dPV, dPH = antennaList.dV, antennaList.dH, antennaList.dPV, antennaList.dPH

            # posições dos elementos, linha por linha; eixo x horizontal
            xCoord = np.arange(nH) * dH * lam
            for ph in range(2, nPH + 1):
                xCoord = np.concatenate((xCoord, xCoord + (ph - 1) * dPH * lam))
            xCoord = np.tile(xCoord, nV * nPV)
            yCoord = np.zeros_like(xCoord)

            zCoord = np.arange(nV) * dV * lam
            for pv in range(2, nPV + 1):
                zCoord = np.concatenate((zCoord, zCoord + (pv - 1) * dPV * lam))
            zCoord = np.repeat(zCoord, nH * nPH)

            antennaArray.element_position = np.vstack((xCoord, yCoord, zCoord))

            # rotaciona o diagrama (antenas setoriais)
            antennaArray.rotate_pattern(antennaList.azimuth, 'z')

            antennaPositions = np.asarray(antennaList.positionList)[:, 0]
        else:
            antennaArray = qd_arrayant('omni')
            antennaArray.no_elements = antennaList.nTX
            antennaArray.center_frequency = self.centerFrequencyGHz * 1e9
            lam = 299792458 / antennaArray.center_frequency
            extra_spacing_factor = 1  # fator vezes espaçamento lambda/2
            nTX = int(antennaList.nTX)
            # elementos espaçados de lambda/2 na direção y
            antennaArray.element_position = np.vstack((
                np.zeros(nTX),
                np.arange(nTX) * (extra_spacing_factor * lam / 2),
                np.zeros(nTX)))
            antennaPositions = np.asarray(antennaList.positionList)[:, 0]
        return antennaArray, antennaPositions

    def _get_Rb_trace(self, channel):
        """FFT no eixo 4, remoção da banda de guarda e subamostragem."""
        HfftLarge = np.fft.fft(channel, n=self.nFFT, axis=4)
        half = self.nSubcarrierSlot // 2
        idx = np.concatenate((np.arange(self.nFFT - half, self.nFFT), np.arange(1, half + 1)))
        Hfft = HfftLarge[:, :, :, :, idx]
        return Hfft[:, :, :, :, ::self.fftSamplingInterval]


def check_quadriga_src():
    """Verifica a presença de ``quadriga_src`` (como em smallScaleFading.Container)."""
    return os.path.isdir('quadriga_src') and os.path.isdir(os.path.join('quadriga_src', '@qd_arrayant'))
