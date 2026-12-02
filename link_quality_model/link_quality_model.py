"""Equivalente a linkQualityModel.LinkQualityModel (Vienna 5G SL Simulator).

Gera a SINR pós-equalização para um enlace: para cada camada de cada RB
alocado ao usuário considerado.

Uso: construtor -> ``set_link_parameters`` -> ``update_macroscopic`` (por
segmento) -> ``update_small_scale`` (por slot) -> ``get_post_eq_sinr``.

Suposições (Vienna):
    - receptor zero forcing;
    - canal constante durante um slot (sem short block fading);
    - vários enlaces desejados possíveis (MBSFN, DAS, RRH) com mesma
      alocação e número de camadas.

Convenções do porte (0-based):
    - ``scheduling.DL.assignedRBs``: índices lineares 0-based column-major na
      grade [nRBFreq x nRBTime] (iRBFreq + nRBFreq*iRBTime);
      ``iRBFreq``/``iRBTime``: índices 0-based de frequência/tempo.
    - ``desired``, ``interferer``, ``isActive``, ``numerologyInterferer``:
      arrays booleanos [nTransmitters].
    - ``channel``: lista [nTransmitters] de objetos/dicts com ``H``
      [nRX x nTX x nTimeSamples x nFreqSamples].
    - ``baseStationScheduling.precoder`` e ``scheduling.DL.precoder``: "struct
      array" 2D (np.ndarray de objetos ou lista de listas) cujos elementos
      têm o campo ``W``; acessados como [iFreq, iTime] / [iRB, iDes].
    - ``antennaBsMapper.antennaBsMap``: valores 0-based.

Referência: J. Colom Ikuno, "System Level Modeling and Optimization of the
LTE Downlink", cap. 3.1.1.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from ._stubs import HiddenHandle, todB, dBto, get_dl_transmission_parameters


# ---------------------------------------------------------------------------
# helpers de acesso (structs/struct arrays do MATLAB)
# ---------------------------------------------------------------------------

def _get_H(ch):
    return ch["H"] if isinstance(ch, dict) else ch.H


def _get_W(entry):
    return entry["W"] if isinstance(entry, dict) else entry.W


def _index2(container, i, j):
    """Acessa um elemento de um struct array 2D ``container(i, j)`` (0-based)."""
    if isinstance(container, np.ndarray):
        if container.ndim == 1:
            if j != 0:
                raise IndexError("struct array 1D acessado com segundo índice != 0")
            return container[i]
        return container[i, j]
    if isinstance(container, (list, tuple)):
        e = container[i]
        if isinstance(e, (list, tuple, np.ndarray)):
            return e[j]
        if j != 0:
            raise IndexError("struct array 1D acessado com segundo índice != 0")
        return e
    # escalar (struct 1x1)
    if i == 0 and j == 0:
        return container
    raise IndexError("struct escalar acessado com índice != 0")


def _mtimes(*ms):
    """Produto matricial em cadeia aceitando escalares (como ``*`` do MATLAB)."""
    out = ms[0]
    for m in ms[1:]:
        if np.ndim(out) == 0 or np.ndim(m) == 0:
            out = out * m
        else:
            out = np.asarray(out) @ np.asarray(m)
    return out


def _layer_indices(mapping_entry, nLayer):
    """Converte a entrada de layerMapping.get_mapping para índices 0-based.

    NOTE: o porte atual de parameters.transmissionParameters.LayerMapping
    retorna índices 1-based (como no MATLAB). Detectamos pelo máximo.
    """
    idx = np.asarray(mapping_entry, dtype=int).reshape(-1)
    if idx.size and idx.max() >= nLayer:
        idx = idx - 1
    return idx


class LinkQualityModel(HiddenHandle, ABC):
    """Modelo de qualidade de enlace (abstrato)."""

    def __init__(self, params, resourceGrid, antennaBsMapper=None):
        """Inicializa o modelo.

        input:
            params:          parameters.Parameters
            resourceGrid:    parameters.resourceGrid.ResourceGrid (DL)
            antennaBsMapper: tools.AntennaBsMapper
        """
        # --- propriedades públicas
        self.receiver = None
        self.desired = None
        self.nInt = None
        self.nTransmitters = None
        self.channel = None
        self.noise = None
        self.sicInterference = 0
        self.macroscopicFadingW = None
        self.nLayer = None
        self.nomaPowerShare = None
        self.powerRB = None
        self.rxPowerW = None
        self.isActive = None
        self.receiveFilter = None
        self.resourceGrid = None
        self.calculateIni = None
        self.iniCache = None
        self.posteqSinr = None
        self.signal = None
        self.interLayerInterference = None
        self.postEqNoise = None
        self.interference = None
        self.postEqIniPower = None
        self.antennaBsMapper = None
        # --- propriedades com SetAccess = protected
        self.transmitter = None
        self.interferer = None
        self.numerologyInterferer = None
        self.blerCurves = None
        self.layerMapping = None
        self.nomaInterferenceFactor = None
        self.indexRB = None
        self.indexRBFreq = None
        self.indexRBTime = None
        self.nRBscheduled = None
        self.userCount = None

        self.resourceGrid = resourceGrid
        self.calculateIni = params.calculateIni

        dl = get_dl_transmission_parameters(params)
        self.nomaInterferenceFactor = params.noma.interferenceFactorSic
        self.blerCurves = dl.blerCurves
        self.layerMapping = dl.layerMapping

        self.antennaBsMapper = antennaBsMapper

    # ------------------------------------------------------------------
    # métodos abstratos
    @abstractmethod
    def get_inter_layer_interference(self):
        """xi: [nLayer x nRBscheduled x nDes]double."""

    @abstractmethod
    def get_signal_power_fraction(self):
        """zeta: [nLayer x nRBscheduled x nDes]double."""

    @abstractmethod
    def set_receive_filter(self):
        """Calcula e define receiveFilter."""

    # ------------------------------------------------------------------
    @property
    def nDes(self):
        """[1x1]integer número de transmissores desejados."""
        return int(np.sum(self.desired))

    # ------------------------------------------------------------------
    # inicialização
    def set_link_parameters(self, transmitter, receiver, iniCache):
        """Define os parâmetros do enlace.

        input:
            transmitter: [nTransmitters]lista de antenas da rede
            receiver:    elemento de rede receptor (User)
            iniCache:    linkQualityModel.InterNumerologyInterference
        """
        self.receiver = receiver
        self.iniCache = iniCache
        self.transmitter = list(transmitter)
        self.nTransmitters = len(self.transmitter)
        self.numerologyInterferer = np.array([t.numerology for t in self.transmitter]) != receiver.numerology
        self.noise = dBto(receiver.thermalNoisedB)

    # ------------------------------------------------------------------
    # atualizações
    def update_macroscopic(self, macroscopicFadingW, desired):
        """Atualiza parâmetros macroscópicos (por segmento).

        input:
            macroscopicFadingW: [nTransmitters]double
            desired:            [nTransmitters]logical
        """
        self.macroscopicFadingW = np.asarray(macroscopicFadingW, dtype=float).reshape(-1)
        self.desired = np.asarray(desired, dtype=bool).reshape(-1)
        self.interferer = ~self.desired

    def update_small_scale(self, smallScaleFading):
        """Atualiza parâmetros de pequena escala (por slot).

        input:
            smallScaleFading: [nTransmitters]lista com campo H
        """
        self.channel = smallScaleFading
        self.set_scheduling()
        self.isActive = np.array([t.baseStationScheduling.hasUsers for t in self.transmitter], dtype=bool)

        # interferentes: antenas ativas que não são desejadas
        self.interferer = ~self.desired & self.isActive
        self.nInt = int(np.sum(self.interferer))

        self.set_power_dl()
        self.set_receive_filter()
        self.sicInterference = np.zeros((self.nLayer, self.nRBscheduled))

    # ------------------------------------------------------------------
    # cálculos
    def get_post_eq_sinr(self):
        """SINR pós-equalização em dB.

        output:
            posteqSinrdB: [nLayer x nRBFreq x nRBTime]double
        """
        self.postEqIniPower = self.get_ini_power()

        self.posteqSinr = np.zeros((self.nLayer, self.resourceGrid.nRBFreq, self.resourceGrid.nRBTime))

        xi = self.get_inter_layer_interference()
        zeta = self.get_signal_power_fraction()
        psi = self.get_noise_enhancement()
        theta = self.get_interference_enhancement_dl()

        self.successive_interference_cancellation(psi, xi, zeta, theta, self.postEqIniPower)

        sinr = self.calculate_post_equalization_sinr(
            psi, xi, zeta, theta, self.rxPowerW, self.nomaPowerShare, self.postEqIniPower)
        if self.nRBscheduled:
            self.posteqSinr[:, self.indexRBFreq, self.indexRBTime] = sinr

        return todB(self.posteqSinr)

    def calculate_post_equalization_sinr(self, psi, xi, zeta, theta, rxPower, nomaPowerShare, iniPower):
        """SINR pós-equalização por RB a partir dos coeficientes.

        input:
            psi, xi, zeta:  [nLayer x nRB x nDes]double
            theta:          [nLayer x nRB x nInt]double
            rxPower:        [nLayer x nRB x nTransmitters]double em W
            nomaPowerShare: [nLayer]double
            iniPower:       [nLayer x nRB]double
        output:
            sinr: [nLayer x nRB]double (array vazio se nRBscheduled == 0)
        """
        if self.nRBscheduled == 0:
            return np.zeros((0, 0))

        share = np.asarray(nomaPowerShare, dtype=float).reshape(-1, 1)
        userCount = np.asarray(self.userCount, dtype=float).reshape(1, -1)[:, :, np.newaxis]

        self.signal = np.sum(zeta * rxPower[:, :, self.desired] / userCount, axis=2) * share
        self.interLayerInterference = np.sum(xi * rxPower[:, :, self.desired], axis=2)
        self.postEqNoise = np.sum(psi * self.noise, axis=2)
        self.interference = np.sum(theta * rxPower[:, :, self.interferer], axis=2)

        with np.errstate(divide="ignore", invalid="ignore"):
            return self.signal / (self.interLayerInterference + self.postEqNoise + self.interference
                                  + iniPower + self.sicInterference)

    def get_interference_enhancement_dl(self):
        """Aumento de interferência theta (DL, considera MU-MIMO).

        output:
            theta: [nLayer x nRBscheduled x nInt]double
        """
        theta = np.zeros((self.nLayer, self.nRBscheduled, self.nInt))

        intH = [ch for ch, m in zip(self.channel, self.interferer) if m]
        intAntennas = [t for t, m in zip(self.transmitter, self.interferer) if m]

        timeH = 0  # uma realização de canal por slot

        for iRB in range(self.nRBscheduled):
            iFreq = int(self.indexRBFreq[iRB])
            iTime = int(self.indexRBTime[iRB])
            # MATLAB receiveFilter(:,:,iRB) em array 4D == (:,:,iRB,1)
            F = self.receiveFilter[:, :, iRB, 0]

            for iInt in range(self.nInt):
                H = _get_H(intH[iInt])[:, :, timeH, iFreq]
                Wa = intAntennas[iInt].W_a
                W = _get_W(_index2(intAntennas[iInt].baseStationScheduling.precoder, iFreq, iTime))
                theta[:, iRB, iInt] = np.sum(np.abs(_mtimes(F, H, Wa, W)) ** 2, axis=1)
        return theta

    def get_noise_enhancement(self):
        """Aumento de ruído psi: [nLayer x nRBscheduled x nDes]double."""
        return np.sum(np.abs(self.receiveFilter) ** 2, axis=1)

    def successive_interference_cancellation(self, psi, xi, zeta, theta, iniPower):
        """Define sicInterference e realiza SIC onde necessário (NOMA)."""
        epsilon = 1  # potência total de interferência do outro usuário

        share = np.asarray(self.nomaPowerShare, dtype=float).reshape(-1, 1)
        desiredPower = np.sum(self.rxPowerW[:, :, self.desired], axis=2)

        if share[0, 0] < 0.5:  # usuário NOMA próximo: realizar SIC
            self.sicInterference = share * desiredPower
            SINR = self.calculate_post_equalization_sinr(
                psi, xi, zeta, theta, self.rxPowerW, 1 - share, iniPower)

            if self.failure_sic(SINR):
                self.receiver.scheduling.DL.nomaPowerShare = np.zeros(self.nLayer)

            epsilon = self.nomaInterferenceFactor

        # NOTE: para usuários OMA nomaPowerShare = 1 e sicInterference = 0;
        # para usuários NOMA distantes epsilon = 1
        self.sicInterference = epsilon * (1 - share) * desiredPower

    # ------------------------------------------------------------------
    # métodos protegidos
    def get_ini_power(self):
        """Potência de interferência inter-numerologia [nLayer x nRBscheduled] em W."""
        iniPower = np.zeros((self.nLayer, self.nRBscheduled))

        iniAntennaIndices = np.arange(self.nTransmitters)
        if self.calculateIni == 1:
            antMap = np.asarray(self.antennaBsMapper.antennaBsMap).astype(int)
            desAnt = [t for t, d in zip(self.transmitter, self.desired) if d][0]
            bsIndex = antMap[desAnt.id, 0]
            # NOTE (Vienna): antMap(antMap(:,3)) indexa linearmente a 1a coluna
            # pelas linhas dadas pela 3a coluna (índice total de sub BS)
            desiredBS = antMap[antMap[:, 2], 0] == bsIndex
            iniAntennaIndices = iniAntennaIndices[desiredBS & self.interferer]
        else:
            iniAntennaIndices = iniAntennaIndices[self.numerologyInterferer & self.interferer]

        if not self.calculateIni or iniAntennaIndices.size == 0:
            return iniPower

        desAnt = [t for t, d in zip(self.transmitter, self.desired) if d][0]
        numDes = desAnt.numerology

        allRBs = np.arange(self.resourceGrid.nRBFreq)

        for iAnt in iniAntennaIndices:
            ant = self.transmitter[iAnt]
            numInt = ant.numerology
            iniFactors = self.iniCache.get_factors(numInt, numDes)

            macroFading = self.macroscopicFadingW[iAnt]
            Wa = ant.W_a

            bsScheduling = ant.baseStationScheduling
            # NOTE: fator de INI soma todas as subportadoras do RB -> potência
            # por subportadora (divisão pelo número de subportadoras)
            txPower = (np.asarray(bsScheduling.powerAllocation, dtype=float)
                       / self.nLayer / self.resourceGrid.nSubcarrierRb(numDes))
            if txPower.ndim == 1:
                txPower = txPower[:, np.newaxis]
            intH = _get_H(self.channel[iAnt])
            precoders = bsScheduling.precoder
            rbGridMask = np.asarray(bsScheduling.rbGridMask, dtype=bool)
            if rbGridMask.ndim == 1:
                rbGridMask = rbGridMask[:, np.newaxis]

            for iRB in range(self.nRBscheduled):
                iTime = int(np.asarray(self.receiver.scheduling.DL.iRBTime).reshape(-1)[iRB])
                iFreqDes = int(self.indexRBFreq[iRB])
                F = self.receiveFilter[:, :, iRB, 0]

                for iFreqInt in allRBs[rbGridMask[:, iTime]]:
                    W = _get_W(_index2(precoders, iFreqInt, iTime))
                    iniPower[:, iRB] = iniPower[:, iRB] + (
                        np.sum(np.abs(_mtimes(F, intH[:, :, 0, iFreqDes], Wa, W)) ** 2, axis=1)
                        * iniFactors[iFreqInt, iFreqDes] * txPower[iFreqInt, iTime] * macroFading)
        return iniPower

    def set_scheduling(self):
        """Lê as informações de escalonamento (DL) do receptor."""
        dl = self.receiver.scheduling.DL
        self.indexRB = np.asarray(dl.assignedRBs, dtype=int).reshape(-1)
        self.indexRBFreq = np.asarray(dl.iRBFreq, dtype=int).reshape(-1)
        self.indexRBTime = np.asarray(dl.iRBTime, dtype=int).reshape(-1)
        self.nRBscheduled = int(dl.nRBscheduled)
        self.nLayer = int(dl.nLayer)
        self.nomaPowerShare = np.asarray(dl.nomaPowerShare, dtype=float).reshape(-1)
        desTransmitter = [t for t, d in zip(self.transmitter, self.desired) if d]
        # NOTE: o escalonamento deve ser igual para todas as antenas desejadas
        userCount = np.asarray(desTransmitter[0].baseStationScheduling.userCount)
        if userCount.ndim >= 2:
            uc = userCount[self.indexRBFreq, self.indexRBTime]
        else:
            uc = userCount[self.indexRB]
        # [1 x nRBscheduled] (como userCount(indexRB)' no MATLAB)
        self.userCount = uc.reshape(1, -1)

    def set_power_dl(self):
        """Atualiza potências recebidas (rxPowerW, powerRB)."""
        nRBFreq = self.resourceGrid.nRBFreq
        nRBTime = self.resourceGrid.nRBTime
        self.rxPowerW = np.zeros((self.nLayer, max(1, self.nRBscheduled), self.nTransmitters))
        self.powerRB = np.zeros((nRBFreq, nRBTime, self.nTransmitters))

        for iAnt in range(self.nTransmitters):
            pa = np.asarray(self.transmitter[iAnt].baseStationScheduling.powerAllocation, dtype=float)
            self.powerRB[:, :, iAnt] = self.macroscopicFadingW[iAnt] * pa.reshape(nRBFreq, nRBTime, order="F")
            for iRB in range(self.nRBscheduled):
                self.rxPowerW[:, iRB, iAnt] = (self.powerRB[self.indexRBFreq[iRB], self.indexRBTime[iRB], iAnt]
                                               / self.nLayer)

    def failure_sic(self, sinr):
        """Avalia se o cancelamento de interferência falhou.

        input:
            sinr: [nLayer x nRB]double SINR da transmissão a cancelar
        output:
            isFailure: [1x1]logical
        """
        isFailure = False
        sinr = np.asarray(sinr)
        if sinr.size == 0:
            # NOTE: no MATLAB isso daria erro de indexação; aqui não há falha
            return isFailure

        dl = self.receiver.scheduling.DL
        nCodeword = int(dl.nCodeword)
        rv = np.asarray(dl.harqCodewordRV).reshape(-1)
        mapping = self.layerMapping.get_mapping(nCodeword, dl.nLayer)

        for iCodeword in range(nCodeword):
            sinrCodeword = sinr[_layer_indices(mapping[iCodeword], dl.nLayer), :]
            cqi = 6  # CQI do codeword do usuário distante
            effectiveSINR = self.receiver.userFeedback.DL.sinrAverager.average(
                sinrCodeword.reshape(-1, order="F"), cqi)
            # get_bler recebe o valor de CQI (0-based); no MATLAB getBler(.., cqi+1, ..)
            bler = self.blerCurves.get_bler(effectiveSINR, cqi, int(rv[iCodeword]))
            isFailure = isFailure or bool(np.random.rand() < np.asarray(bler).reshape(-1)[0])
        return isFailure

    # ------------------------------------------------------------------
    def copy(self):
        """Cópia rasa do objeto (arrays numpy copiados, handles compartilhados).

        NOTE: no Vienna, ZeroForcing.copy chama o construtor com argumentos
        incompletos e ``copy@LinkQualityModel(obj, c)``, que não existe
        (código quebrado/nunca usado). Aqui fazemos uma cópia rasa onde os
        arrays (semântica de valor no MATLAB) são duplicados.
        """
        cls = type(self)
        new = cls.__new__(cls)
        for name, value in vars(self).items():
            new.__dict__[name] = value.copy() if isinstance(value, np.ndarray) else value
        return new
