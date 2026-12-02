"""Equivalente a cellManagement.CellAssociation (Vienna 5G SL Simulator).

Calcula o SINR wideband e define a associação de células. A
``cellAssociationStrategy`` decide qual métrica é usada para parear BS e
usuário; cada usuário é servido pela antena/BS com a maior métrica. Considera
o ``cellAssociationBias`` e as tecnologias/numerologias (só associa usuários a
antenas compatíveis). Também calcula a potência macroscópica recebida.

Convenção de índices (0-based): ``userToAntassignment``, ``userToBSassignment``
e ``userToSubBSassignment`` guardam índices 0-based; o valor -1 significa
"nenhuma antena compatível" (o Vienna usa 0 para isso). Os pares NOMA guardam
índices 0-based dentro da lista de usuários anexados à BS.
"""
import warnings

import numpy as np

from tools.hidden_handle import HiddenHandle
from tools.db_to import db_to
from tools.to_db import to_db
from parameters.setting.cell_association_strategy import CellAssociationStrategy
from parameters.setting.must_idx import MUSTIdx


def _is_instance_by_name(obj, class_name):
    """isa(obj, 'pacote.Classe') sem depender do pacote ainda não portado."""
    return any(klass.__name__ == class_name for klass in type(obj).__mro__)


def _bias_db_for(bias_container, base_station_type):
    """cellAssociationBiasdB(baseStationType): aceita dict (indexado pelo enum)
    ou sequência (indexada por int(enum)-1, já que o enum do Vienna é 1-based)."""
    if isinstance(bias_container, dict):
        return bias_container[base_station_type]
    return np.asarray(bias_container).reshape(-1)[int(base_station_type) - 1]


def _empty_cell():
    """Equivalente ao [] de uma célula de cell array vazia."""
    return np.zeros((0, 0), dtype=int)


class CellAssociation(HiddenHandle):
    """Associação usuário <-> antena/BS e SINR wideband.

    Propriedades:
        userToBSassignment:    [nUsers x nSegment]int índice (0-based) da BS
        userToSubBSassignment: [nUsers x nSegment]int índice (0-based) da sub-BS
        userToAntassignment:   [nUsers x nSegment]int índice (0-based) da antena
        nomaUserPairing:       [nBaseStations][nSegment] arrays [2 x nNOMA] de pares NOMA
                               (linha 0: usuário distante; linha 1: usuário próximo que faz SIC)
        compatibilityMatrix:   [nAntennas x nUsers x nSegment]bool
        chunkConfig:           simulation.ChunkConfig
        antennaTransmitPower:  [nAntennas]double potências de transmissão em W
        nUsers, nAntennas, nBaseStations, nSegment: int
        cellAssociationBias:   [nAntennas]double bias (linear)
    """

    def __init__(self, chunkConfig):
        """
        input:
            chunkConfig: simulation.ChunkConfig
        """
        self.userToBSassignment = None
        self.userToSubBSassignment = None
        self.userToAntassignment = None

        self.chunkConfig = chunkConfig
        antennas = [ant for bs in chunkConfig.baseStationList for ant in bs.antennaList]
        userList = list(chunkConfig.userList)
        self.nUsers = len(userList)
        self.nAntennas = len(antennas)
        self.nSegment = int(np.sum(chunkConfig.isNewSegment))
        self.nBaseStations = len(chunkConfig.baseStationList)

        # bias de associação para células pequenas em cada enlace
        biasdB = chunkConfig.params.pathlossModelContainer.cellAssociationBiasdB
        self.cellAssociationBias = db_to(np.array([_bias_db_for(biasdB, ant.baseStationType) for ant in antennas],
                                                  dtype=float))
        # potências de transmissão das antenas
        self.antennaTransmitPower = np.array([ant.transmitPower for ant in antennas], dtype=float)

        # matriz de compatibilidade de tecnologia [nAntennas x nUsers]
        antTech = np.array([ant.technology for ant in antennas], dtype=object)
        ueTech = np.array([ue.technology for ue in userList], dtype=object)
        technologyCompatibility = antTech[:, np.newaxis] == ueTech[np.newaxis, :]
        # matriz de compatibilidade de numerologia [nAntennas x nUsers]
        antNum = np.array([ant.numerology for ant in antennas], dtype=object)
        ueNum = np.array([ue.numerology for ue in userList], dtype=object)
        numerologyCompatibility = antNum[:, np.newaxis] == ueNum[np.newaxis, :]
        # combina e replica para todos os segmentos
        compat = np.logical_and(technologyCompatibility.astype(bool), numerologyCompatibility.astype(bool))
        compat = compat.reshape(self.nAntennas, self.nUsers)
        self.compatibilityMatrix = np.repeat(compat[:, :, np.newaxis], self.nSegment, axis=2)

        # inicialização dos pares NOMA
        self.nomaUserPairing = [[_empty_cell() for _ in range(self.nSegment)] for _ in range(self.nBaseStations)]

    def set_cell_association_table(self, macroscopicFadingW, userNoisePowersW):
        """Define a tabela de associação de células.

        Calcula a métrica de associação para todos os enlaces, define NaN para
        enlaces incompatíveis e aplica o bias. Escolhe o enlace de maior métrica
        e define userToBSassignment (constante dentro de um segmento).

        input:
            macroscopicFadingW: [nAntennas x nUsers x nSegment]double fading macroscópico em W
            userNoisePowersW:   [nUsers]double potência de ruído de cada usuário (banda toda) em W
        output:
            receivePowerdB: [nAntennas x nUsers x nSegment]double potência recebida em dB
            widebandSinrdB: [nUsers x nSegment]double SINR wideband em dB
        """
        macroscopicFadingW = np.asarray(macroscopicFadingW, dtype=float).reshape(
            self.nAntennas, self.nUsers, self.nSegment)
        widebandSinrdB = np.zeros((self.nUsers, self.nSegment))

        receivePower = self.antennaTransmitPower[:, np.newaxis, np.newaxis] * macroscopicFadingW
        receivePowerdB = to_db(receivePower)
        widebandSinr = self.get_wideband_sinr(receivePower, userNoisePowersW)

        strategy = self.chunkConfig.params.cellAssociationStrategy
        if strategy == CellAssociationStrategy.maxSINR:
            cellAssociationMetric = widebandSinr.copy()
        elif strategy == CellAssociationStrategy.maxReceivePower:
            cellAssociationMetric = receivePower.copy()
        else:
            warnings.warn('The chosen cell association metric is invalid. Maximum SINR will be used.')
            cellAssociationMetric = widebandSinr.copy()

        # métrica de enlaces incompatíveis = NaN
        cellAssociationMetric[~self.compatibilityMatrix] = np.nan

        self.set_user_to_ant_assignment(cellAssociationMetric * self.cellAssociationBias[:, np.newaxis, np.newaxis])

        for iSegment in range(self.nSegment):
            for iUser in range(self.nUsers):
                iAnt = self.userToAntassignment[iUser, iSegment]
                # NOTE: no Vienna, associação 0 (nenhuma antena) causaria erro de índice aqui
                widebandSinrdB[iUser, iSegment] = to_db(widebandSinr[iAnt, iUser, iSegment]) if iAnt >= 0 else np.nan
        return receivePowerdB, widebandSinrdB

    def set_user_to_ant_assignment(self, cellAssociationMetric):
        """Seleciona o enlace com a maior métrica; empates são resolvidos aleatoriamente.

        input:
            cellAssociationMetric: [nAntennas x nUsers x nSegment]double (já com o bias)
        """
        metric = np.asarray(cellAssociationMetric, dtype=float)
        nAnt, nUsers = metric.shape[0], metric.shape[1]
        metric3 = metric.reshape(nAnt, nUsers, -1)
        nSeg = metric3.shape[2]

        # máximo na dimensão das antenas (ignora NaN, como o max do MATLAB)
        maxAssValues = np.fmax.reduce(metric3, axis=0, keepdims=True) if nAnt > 0 \
            else np.full((1, nUsers, nSeg), np.nan)

        # uma amostra uniforme por coluna (usuário, segmento), em ordem column-major como no Vienna
        randValues = np.random.rand(nUsers * nSeg).reshape(nUsers, nSeg, order='F')

        userToAntAssignmentArray = np.full((nUsers, nSeg), -1, dtype=int)
        for iSeg in range(nSeg):
            for iUser in range(nUsers):
                candidates = np.flatnonzero(metric3[:, iUser, iSeg] == maxAssValues[0, iUser, iSeg])
                nMax = len(candidates)
                if nMax > 0:
                    # ceil(rand*nMax) (1-based) -> floor(rand*nMax) (0-based)
                    choice = min(int(np.ceil(randValues[iUser, iSeg] * nMax)) - 1, nMax - 1)
                    userToAntAssignmentArray[iUser, iSeg] = candidates[max(choice, 0)]

        # associação -1 se nenhuma antena satisfaz as restrições de tecnologia
        userToAntAssignmentArray[np.isnan(maxAssValues[0])] = -1

        self.userToAntassignment = userToAntAssignmentArray
        mapper = self.chunkConfig.antennaBsMapper
        get_bs = getattr(mapper, 'get_bs_index', None) or getattr(mapper, 'get_b_sindex')
        get_sub = getattr(mapper, 'get_sub_bs_index', None) or getattr(mapper, 'get_sub_b_sindex')
        self.userToBSassignment = get_bs(userToAntAssignmentArray)
        self.userToSubBSassignment = get_sub(userToAntAssignmentArray)

        # pares de usuários NOMA
        for iSeg in range(self.nSegment):
            self.set_noma_user_pairing(maxAssValues[0, :, iSeg], iSeg)

    def get_wideband_sinr(self, receivedPowerArray, userNoisePowersW):
        """SINR preliminar usado na associação de células (sem escalonamento,
        apenas fading macroscópico e interferência das BSs não desejadas).

        input:
            receivedPowerArray: [nAntennas x nUsers x nSegment]double
            userNoisePowersW:   [nUsers]double
        output:
            SINRArrayDL: [nAntennas x nUsers x nSegment]double SINR linear
        """
        receivedPowerArray = np.asarray(receivedPowerArray, dtype=float)
        desiredMat = np.eye(self.nAntennas)

        userNoisePowerArray = np.broadcast_to(
            np.asarray(userNoisePowersW, dtype=float).reshape(1, self.nUsers, 1),
            (self.nAntennas, self.nUsers, self.nSegment))

        interfererMat = np.logical_not(desiredMat).astype(float)
        # pondera a interferência de BSs compostas para não dobrá-la
        interfererMat = self.get_spectrum_sharing_power_weight() * interfererMat

        interferencePowersArray = np.zeros((self.nAntennas, self.nUsers, self.nSegment))
        for iSeg in range(self.nSegment):
            interferencePowersArray[:, :, iSeg] = interfererMat @ receivedPowerArray[:, :, iSeg]

        with np.errstate(divide='ignore', invalid='ignore'):
            return receivedPowerArray / (userNoisePowerArray + interferencePowersArray)

    def get_spectrum_sharing_power_weight(self):
        """Matriz de pesos que estima a mudança na interferência devida ao
        compartilhamento de espectro.

        output:
            powerWeightMat: [nAntennas x nAntennas]double
        """
        bsList = self.chunkConfig.baseStationList
        # BSs CompositeBsTech (networkElements.bs.compositeBsTyps.CompositeBsTech)
        isCompBStech = np.array([_is_instance_by_name(bs, 'CompositeBsTech') for bs in bsList], dtype=bool)
        nAntBS = np.array([bs.nAnt for bs in bsList], dtype=int)
        isCompBStechAnt = np.repeat(isCompBStech, nAntBS)
        nAntPerBS = np.repeat(nAntBS, nAntBS)

        # distribui a potência igualmente entre as tecnologias
        antweight = np.ones(self.nAntennas)
        antweight[isCompBStechAnt] = antweight[isCompBStechAnt] / nAntPerBS[isCompBStechAnt]

        powerWeightMat = np.tile(antweight, (self.nAntennas, 1))
        powerWeightMat = np.minimum(powerWeightMat, powerWeightMat.T)

        # elementos com a mesma BS
        bsOfAnt = self.chunkConfig.antennaBsMapper.antennaBsMap[:, 0]
        sameBSMat = np.tile(bsOfAnt, (self.nAntennas, 1))
        sameBSMat = sameBSMat == sameBSMat.T

        isCompBSMat = np.tile(isCompBStechAnt, (self.nAntennas, 1))

        # zera onde o interferente é CompositeBsTech na mesma BS
        powerWeightMat[np.logical_and(sameBSMat, isCompBSMat)] = 0
        return powerWeightMat

    def update_users_attached_to_base_stations(self, iSegment):
        """Atualiza os usuários anexados a cada BS para o segmento ``iSegment`` (0-based).

        Deve ser chamada no início de cada segmento ou quando a associação mudar.
        """
        userList = list(self.chunkConfig.userList)
        for iBS, bs in enumerate(self.chunkConfig.baseStationList):
            actUserassignmentDL = self.userToBSassignment[:, iSegment] == iBS
            bs.attachedUsers = [ue for ue, att in zip(userList, actUserassignmentDL) if att]

            # pares NOMA deste segmento
            bs.nomaPairs = self.nomaUserPairing[iBS][iSegment]

            # repassa às sub-BSs, se houver
            if _is_instance_by_name(bs, 'CompositeBasestation'):
                for iSub in bs.subBaseStationList:
                    iSub.nomaPairs = bs.nomaPairs

    def set_noma_user_pairing(self, cellAssociationMetric, iSegment):
        """Pareia usuários para transmissão NOMA.

        Dois usuários são pareados se a diferença da métrica (potência recebida
        ou SINR) for maior que ``params.noma.deltaPairdB``.

        input:
            cellAssociationMetric: [nUsers]double métrica de associação de cada usuário
            iSegment:              [1x1]int índice (0-based) do segmento
        """
        noma = self.chunkConfig.params.noma
        if noma.mustIdx != MUSTIdx.Idx00:
            cellAssociationMetric = np.asarray(cellAssociationMetric, dtype=float).reshape(-1)
            for iBS in range(self.nBaseStations):
                attachedUser = self.userToBSassignment[:, iSegment] == iBS
                metricAttachedUser = to_db(cellAssociationMetric[attachedUser])
                nUser = len(metricAttachedUser)
                indexSorted = np.argsort(metricAttachedUser, kind='stable')
                powerSorted = metricAttachedUser[indexSorted]
                half = nUser // 2
                # diferença da métrica para possíveis pares (maiores - menores)
                deltaPower = powerSorted[::-1][:half] - powerSorted[:half]
                nomaUser = deltaPower > noma.deltaPairdB
                nomaUserArray = np.concatenate((nomaUser, np.zeros(nUser - half, dtype=bool)))
                pairs = np.vstack((indexSorted[nomaUserArray], indexSorted[nomaUserArray[::-1]]))
                # coloca os usuários de alta potência na ordem correta
                if pairs.size > 0:
                    pairs[1, :] = pairs[1, ::-1]
                self.nomaUserPairing[iBS][iSegment] = pairs
