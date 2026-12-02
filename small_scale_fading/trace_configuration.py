"""Equivalente a smallScaleFading.TraceConfiguration (Vienna 5G SL Simulator)."""
import numpy as np


class TraceConfiguration:
    """Coleta os parâmetros de um par usuário-antena para geração/carregamento
    de traces de canal de pequena escala (classe *value* no MATLAB)."""

    def __init__(self):
        self.nTXelements = None     # [1x1]int antenas na BS
        self.nRX = None             # [1x1]int antenas no usuário
        self.channelModel = None    # [1x1]int parameters.setting.ChannelModel
        self.freqCarrierHz = None   # [1x1]double frequência central em Hz
        self.bandwidthHz = None     # [1x1]double largura de banda em Hz
        self.carrierNo = None       # [1x1]int identificador da portadora
        self.numerology = None      # [1x1]int numerologia
        self.speedDoppler = None    # [1x1]double velocidade do usuário em m/s

    @staticmethod
    def set_trace_array(antConfMatrix):
        """Escreve as configurações da matriz [nAntConf x 8] em lista de objetos.

        Colunas: 0 nTXelements, 1 freq. portadora (GHz), 2 banda (MHz),
        3 carrierNo, 4 nRX, 5 channelModel, 6 velocidade (m/s), 7 numerologia.
        """
        antConfMatrix = np.atleast_2d(np.asarray(antConfMatrix, dtype=float))
        nConf = antConfMatrix.shape[0]
        traceConfigs = []
        for iConf in range(nConf):
            tc = TraceConfiguration()
            row = antConfMatrix[iConf, :]
            tc.nTXelements = int(round(row[0]))
            tc.freqCarrierHz = row[1] * 1e9
            tc.bandwidthHz = row[2] * 1e6
            tc.carrierNo = int(round(row[3]))
            tc.nRX = int(round(row[4]))
            tc.channelModel = int(round(row[5]))
            tc.speedDoppler = float(row[6])
            tc.numerology = int(round(row[7]))
            traceConfigs.append(tc)
        return traceConfigs

    def __repr__(self):
        return ('TraceConfiguration(nTXelements=%r, nRX=%r, channelModel=%r, freqCarrierHz=%r, '
                'bandwidthHz=%r, carrierNo=%r, numerology=%r, speedDoppler=%r)' % (
                    self.nTXelements, self.nRX, self.channelModel, self.freqCarrierHz,
                    self.bandwidthHz, self.carrierNo, self.numerology, self.speedDoppler))
