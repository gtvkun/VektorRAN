"""Equivalente a parameters.basestation.Parameters (Vienna 5G SL Simulator).

Superclasse dos cenários de posicionamento de estações base. Contém todos os
parâmetros necessários para a criação das estações base.
"""
import abc
import numbers
import warnings
from types import SimpleNamespace

import numpy as np

from parameters.setting.scheduler_type import SchedulerType
from precoders.precoder_lte_ul import PrecoderLTEUL
from precoders.precoder_5g_ul import Precoder5GUL

from .antennas.omnidirectional import Omnidirectional
from ._stubs import BaseStation, CompositeBsTech, LteDL, wrap_angle_to_180


class Parameters(abc.ABC):
    """Superclasse para cenários de posicionamento de estações base."""

    def __init__(self):
        # parâmetros de antena
        # [1 x nAnt] parameters.basestation.antennas.Parameters
        # Pode ser um único objeto ou uma lista (configurações DAS/DSS).
        self.antenna = Omnidirectional()

        # número de setores da estação base
        # Para cada setor é criado um objeto BaseStation no mesmo local com
        # antenas setoriais de azimutes diferentes.
        self.nSectors = 1

        # parâmetros do precoder de banda base (struct com campo DL)
        #   DL: parameters.precoders.Precoder
        self.precoder = SimpleNamespace()
        self.precoder.DL = LteDL()

        # índices das estações base realizadas (SetAccess = protected)
        # [1 x nBS] índices (0-based) das BSs deste tipo
        self.indices = None

    # ------------------------------------------------------------------
    # métodos abstratos
    # ------------------------------------------------------------------
    @abc.abstractmethod
    def get_estimated_base_station_count(self, params):
        """Estima o número de estações base (útil para estimar o tamanho do resultado).

        input:  parameters.Parameters
        output: [1x1] número de estações base
        """

    @abc.abstractmethod
    def check_parameters(self, params):
        """Função de verificação de parâmetros."""

    @abc.abstractmethod
    def create_base_stations(self, params, buildingList):
        """Cria elementos de rede BS a partir destes parâmetros.

        input:
            params:       parameters.Parameters
            buildingList: [1 x nBuilding] blockages.Building
        output:
            [1 x nBasestations] networkElements.bs.BaseStation
        """

    # ------------------------------------------------------------------
    # métodos públicos
    # ------------------------------------------------------------------
    def set_indices(self, firstIndex, lastIndex):
        """Define os índices das estações base realizadas.

        Equivalente a firstIndex:1:lastIndex (intervalo inclusivo). Os
        índices são guardados como recebidos (o chamador deve passá-los 0-based).
        """
        self.indices = np.arange(firstIndex, lastIndex + 1)

    def copy_private(self, old):
        """Copia propriedades protegidas de old para este objeto."""
        self.indices = None if old.indices is None else np.array(old.indices, copy=True)

    def _antenna_list(self):
        """Retorna self.antenna sempre como lista (equivale a [1 x nAnt])."""
        if isinstance(self.antenna, (list, tuple)):
            return list(self.antenna)
        return [self.antenna]

    # ------------------------------------------------------------------
    # métodos estáticos
    # ------------------------------------------------------------------
    @staticmethod
    def conv_composite_bs_tech(newBaseStations):
        """Converte uma BS normal em CompositeBsTech, dividindo as antenas
        conforme o networkElementSplitter da BS composta, se houver mais de
        uma tecnologia ou numerologia.

        input/output:
            newBaseStations: [1 x nBs] networkElements.bs.BaseStation
        """
        nBs = len(newBaseStations)
        for iBS in range(nBs):
            actBS = newBaseStations[iBS]
            # chama o criador de BS composta se necessário
            technologies = np.unique([ant.technology for ant in actBS.antennaList])
            nTech = technologies.size

            numerology = np.unique([ant.numerology for ant in actBS.antennaList])
            nNum = numerology.size
            if nTech > 1 or nNum > 1:
                newBaseStations[iBS] = CompositeBsTech(actBS)
        return newBaseStations

    # ------------------------------------------------------------------
    # métodos protegidos
    # ------------------------------------------------------------------
    def create_base_stations_common(self, positions, params):
        """Cria cópias da BS especificada por self e params e as posiciona
        nas posições dadas.

        input:
            positions: [2 x nPos] (ou [3 x nPos]) distribuição espacial das BSs
            params:    parameters.Parameters
        output:
            newBaseStations: [1 x nBS] networkElements.BaseStation
        """
        # remapeia para positionList
        positionList = self.get_position_list(positions, params.time.nSlotsTotal)

        # cria BSs
        newBaseStations = self.map_antennas_to_bs(positionList, self.antenna, params)

        # cria precoders de banda base
        precoderDL = self.precoder.DL.generate_precoder(params.transmissionParameters.DL, newBaseStations)

        for iBs in range(len(newBaseStations)):
            newBaseStations[iBs].precoder.DL = precoderDL

        # converte BS para compositeBSTech se necessário
        newBaseStations = self.conv_composite_bs_tech(newBaseStations)
        return newBaseStations

    def get_position_list(self, positions, nSlotsTotal):
        """Gera uma lista de posições no tempo e espaço, assumindo BSs paradas.

        input:
            positions:   [2 x nPos] (ou [3 x nPos]) posições
            nSlotsTotal: número total de slots
        output:
            positionList: [3 x nSlotsTotal x nPos] posição das BSs no tempo e espaço
        """
        positions = np.asarray(positions, dtype=float)
        if positions.ndim == 1:
            positions = positions.reshape(-1, 1)
        nPositions = positions.shape[1]
        # mapeamento 2D -> 3D se necessário
        dimPositions = positions.shape[0]
        if dimPositions == 2:
            positionList = np.vstack([positions, np.zeros((1, nPositions))])
        else:
            positionList = positions
        # separa as posições numa dimensão extra: reshape(positionList, 3, 1, [])
        positionList = positionList.reshape(3, 1, -1, order="F")
        # antenas paradas em todos os slots: duplica no tempo
        positionList = np.tile(positionList, (1, int(nSlotsTotal), 1))
        return positionList

    def map_antennas_to_bs(self, positionList, _antennas, params):
        """Cria BSs duplicadas conforme necessário, com antenas setoriais
        onde cada antena de setor é vista como uma BS separada.

        input:
            positionList: [3 x nSlots x nPos] distribuição espaço-temporal das BSs
            _antennas:    parameters.basestation.antennas.Parameters (não usado)
            params:       parameters.Parameters
        output:
            newBaseStations: [1 x nBS] networkElements.BaseStation
        """
        nPositions = positionList.shape[2]

        # número de BSs por posição
        nBSpPos = self.nSectors

        # número total de BSs: uma para cada posição e setor
        nBS = nPositions * nBSpPos

        # pré-aloca estações base (objetos distintos)
        newBaseStations = [BaseStation() for _ in range(nBS)]

        antennaList = self._antenna_list()

        # cria antenas e as anexa às BSs
        sectorSize = 360 / self.nSectors
        iBS = 0  # 0-based
        for iPos in range(nPositions):
            for antConfig in antennaList:
                # azimute da antena do primeiro setor
                azimuthInit = antConfig.azimuth
                # cria antena para cada setor e anexa à BS
                for iSector in range(self.nSectors):
                    # azimute da antena do setor
                    antConfig.azimuth = float(wrap_angle_to_180(azimuthInit + iSector * sectorSize))
                    # cria antena e anexa ao setor da BS
                    antConfig.create_antenna(antConfig, positionList[:, :, iPos],
                                             newBaseStations[iBS + iSector], params)
                # restaura azimute inicial da configuração de antena
                antConfig.azimuth = azimuthInit
            iBS = iBS + nBSpPos
        return newBaseStations

    def check_parameters_superclass(self, params):
        """Verifica parâmetros da superclasse.

        input:
            params: parameters.Parameters
        """
        antennaList = self._antenna_list()

        # verifica parâmetros de antena e informa o usuário
        tech = np.array([ant.technology for ant in antennaList])
        num = np.array([ant.numerology for ant in antennaList])
        sameTechMat = tech[:, None] == tech[None, :]
        sameNumMat = num[:, None] == num[None, :]
        antPerTechNum = np.sum(sameTechMat & sameNumMat, axis=1)
        if np.any(antPerTechNum > 1):
            warnings.warn("BS:DASNotImplemented - The current implementation of DAS is not finished yet. "
                          "Simulation may run into an error.")

        if params.schedulerParameters.type == SchedulerType.multiUser:
            if len(antennaList) > 1:
                warnings.warn("Multi-user mode is currently not supported for DAS or DSS systems. "
                              "Consider assigning only one antenna per base station.")

        # verifica número de setores
        errorMessage = "error:invalidSetting - The number of sectors nSectors must be a integer between 1 and 6"
        nSectors = self.nSectors
        if (isinstance(nSectors, numbers.Number) and not isinstance(nSectors, bool)
                and np.isfinite(nSectors) and nSectors == np.floor(nSectors)):
            if nSectors < 1 or nSectors > 6:
                raise ValueError(errorMessage)
        else:
            raise ValueError(errorMessage)

        sectorSize = 360 / self.nSectors
        for iAntenna in antennaList:
            # verifica parâmetros das configurações de antena
            iAntenna.check_parameters(params)
            # verifica tamanho do setor e largura de feixe horizontal
            warningMessage = ("warning:SectorAntenna - The setting of number of sectors and antenna type "
                              "might cause high interefence between sectors.")
            if self.nSectors > 1:
                if isinstance(iAntenna, Omnidirectional):
                    warnings.warn(warningMessage)
                else:
                    if 2 * iAntenna.theta3dB > sectorSize * 1.2:
                        warnings.warn(warningMessage)

        # verifica se um precoder de uplink foi escolhido para downlink
        # (precedência MATLAB: (~isempty && isa(LTEUL)) || isa(5GUL))
        if ((self.precoder.DL is not None and isinstance(self.precoder.DL, PrecoderLTEUL))
                or isinstance(self.precoder.DL, Precoder5GUL)):
            warnings.warn("BASTESTATIONPARAMETER:precoder - An uplink precoder has been chosen as the downlink precoder.")
