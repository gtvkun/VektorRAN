"""Equivalente a macroscopicPathlossModel.PathLossManagement (Vienna 5G SL Simulator)."""
import numpy as np

from parameters.setting.base_station_type import BaseStationType
from parameters.setting.indoor import Indoor
from parameters.setting.los import Los
from .free_space import FreeSpace
from .ray_tracing import RayTracing
from ._stubs import Blockage


def _pos3(positionList):
    """Normaliza positionList para [3 x nSlot x nWrap] (MATLAB omite dimensões finais unitárias)."""
    p = np.asarray(positionList, dtype=float)
    if p.ndim == 1:
        p = p.reshape(3, 1, 1)
    elif p.ndim == 2:
        p = p[:, :, None]
    return p


def _first_cc(usedCCs):
    """Primeiro component carrier de uma antena (antCCFreq(:,1) no MATLAB)."""
    if isinstance(usedCCs, (list, tuple, np.ndarray)):
        return usedCCs[0]
    return usedCCs


def _model_map_as_list(pathlossModelContainer):
    """Retorna modelMap linearizado na ordem column-major do MATLAB.

    No Vienna, modelMap é cell [nBSTypes x nIndoor x nLos] indexado
    linearmente; o ID do modelo é sub2ind([nBS, nIndoor, nLos], bs, ind, los).
    No VektorRAN, modelMap pode ser um dict com chave (bs, indoor, los).
    """
    modelMap = pathlossModelContainer.modelMap
    if isinstance(modelMap, dict):
        out = []
        for los in Los:
            for ind in Indoor:
                for bs in BaseStationType:
                    out.append(modelMap[(bs, ind, los)])
        return out
    if isinstance(modelMap, np.ndarray):
        return list(modelMap.ravel(order='F'))
    return list(modelMap)


class PathLossManagement:
    """Classe de gerenciamento de todos os modelos macroscópicos de path loss.

    Convenções de índices (0-based em Python):
      - link2ModelId: ID do modelo 0-based (sub2ind do MATLAB - 1);
      - user.wrapIndicator: índice de wrap 0-based;
      - userParameters[*].indices: índices de usuário 0-based.
    isIndoor / isLos mantêm os valores do MATLAB (1/2 = enums Indoor/Los).
    """

    def __init__(self, pathlossModelContainer, params, buildingList, wallBlockageList):
        """
        input:
            pathlossModelContainer: parameters.PathlossModelContainer
            params:                 parameters.Parameters
            buildingList:           [nBuildings] blockages.Building
            wallBlockageList:       [nWalls] blockages.WallBlockage
        """
        # inicializa os modelos
        self.pathlossModelContainer = pathlossModelContainer
        modelParams = _model_map_as_list(pathlossModelContainer)
        self.nPathLossModels = len(modelParams)
        # [nPathLossModels] lista de todos os modelos em uso
        self.pathLossModels = [FreeSpace(2) for _ in range(self.nPathLossModels)]
        for iModel in range(self.nPathLossModels):
            self.pathLossModels[iModel] = modelParams[iModel].create_path_loss_model(params)

        # parâmetros de receptor (params.userParameters.values)
        userParameters = params.userParameters
        if isinstance(userParameters, dict):
            userParameters = list(userParameters.values())
        self.userParameters = list(userParameters)

        # ambiente para determinar condições de link
        self.buildingList = list(buildingList) if buildingList is not None else []
        self.walls = Blockage.get_ordered_wall_list(self.buildingList, wallBlockageList)
        self.nWalls = len(self.walls)
        self.nBuilding = len(self.buildingList)

        # demais propriedades (definidas em get_pathloss_table)
        self.blockages = None
        self.blockageMapUserAntennas = None
        self.link2ModelId = None
        self.antennas = None
        self.users = None
        self.isNewSegment = None
        self.distance3D = None
        self.distance3DUEAnt = None
        self.distance2D = None
        self.frequencyDL = None
        self.bsTypeList = None
        self.antHeight = None
        self.ueHeight = None
        self.nUsers = None
        self.nAntennas = None
        self.nSegments = None
        self.nSlots = None
        self.nLinks = None
        self.isIndoor = None
        self.isLos = None

    def get_pathloss_table(self, antennas, users, isNewSegment):
        """Tabela de path loss para todos os links possíveis.

        input:
            antennas:     [nAnt] networkElements.bs.Antenna
            users:        [nUsers] networkElements.ue.User
            isNewSegment: [nSlots] bool início de segmento
        output:
            pathLossTableDL: [nAntennas x nUsers x nSegment] path loss em dB
        """
        isNewSegment = np.asarray(isNewSegment, dtype=bool).ravel()
        self.nUsers = len(users)
        self.nAntennas = len(antennas)
        self.nSegments = int(np.sum(isNewSegment))
        self.nSlots = isNewSegment.shape[0]

        self.nLinks = self.nAntennas * self.nSegments * self.nUsers
        self.antennas = antennas
        self.users = users
        self.isNewSegment = isNewSegment

        nU, nA, nS = self.nUsers, self.nAntennas, self.nSegments
        # índices 0-based; ordem idêntica ao MATLAB:
        # antennaIndex = repelem(1:nAnt, nUsers*nSeg)
        antennaIndex = np.repeat(np.arange(nA), nU * nS)
        # userIndex = repmat(1:nUsers, [nSeg,1,nAnt]); userIndex(:).'
        userIndex = np.tile(np.repeat(np.arange(nU), nS), nA)
        # segmentIndex = repmat(1:nSeg, [1, nUsers*nAnt])
        segmentIndex = np.tile(np.arange(nS), nU * nA)
        # NOTE(Vienna): esta ordenação (segmento mais rápido) difere da usada
        # em distance2D/3D e link2ModelId (usuário mais rápido) quando
        # nSegments > 1. Mantido por fidelidade.

        self.distance3D, self.distance2D = self.get_distances(users, antennas, isNewSegment)

        # frequência DL do primeiro CC de cada antena
        antCCFreqDL = np.array([_first_cc(ant.usedCCs).centerFrequencyGHz for ant in antennas], dtype=float)
        self.frequencyDL = antCCFreqDL[antennaIndex]

        # wrapInd: [nAnt x nSeg x nUsers]
        wrapInd = np.stack([np.asarray(u.wrapIndicator).reshape(nA, nS) for u in users], axis=2)
        wrapInd = wrapInd[antennaIndex, segmentIndex, userIndex]

        # antPos = [3 x nSlot x nWraps x nAntennas]
        antPos = np.stack([_pos3(ant.positionList) for ant in antennas], axis=3)
        antennaHeight = antPos[2][isNewSegment]  # [nSeg x nWraps x nAnt]
        self.antHeight = antennaHeight[segmentIndex, wrapInd, antennaIndex]

        # uePos = [3 x nSlot x 1 x nUser]
        uePos = np.stack([_pos3(u.positionList) for u in users], axis=3)
        userHeight = uePos[2][isNewSegment][:, 0, :]  # [nSeg x nUsers]
        self.ueHeight = userHeight[segmentIndex, userIndex]

        # condições de link e seleção do ID do modelo
        self.isIndoor = self.set_is_indoor() + 1
        indoorList = self.isIndoor[:, self.isNewSegment]
        blockageMap = self.create_blockage_map_user_antennas()
        self.isLos = self.set_is_los(blockageMap) + 1
        self.bsTypeList = np.array([int(ant.baseStationType) for ant in antennas], dtype=np.uint32)
        self.blockageMapUserAntennas = blockageMap

        self.link2ModelId = self.get_model_id(self.bsTypeList, indoorList)

        return self.get_sub_pathloss()

    def get_sub_pathloss(self):
        """Encaminha os parâmetros a cada modelo de path loss e monta a tabela.

        output:
            pathLoss: [nAntennas x nUsers x nSegment] path loss em dB
        """
        pathLoss = np.zeros(self.nLinks)

        for iModel in range(self.nPathLossModels):
            dataIds = self.link2ModelId == iModel

            if np.sum(dataIds) == 0:
                # nenhum link usa este modelo
                continue

            # NOTE: necessário para single user, single scenario
            dist3D = self.distance3D.ravel(order='F')
            dist2D = self.distance2D.ravel(order='F')

            if not isinstance(self.pathLossModels[iModel], RayTracing):
                pathLoss[dataIds] = self.pathLossModels[iModel].get_pathloss(
                    self.frequencyDL[dataIds], dist2D[dataIds],
                    dist3D[dataIds], self.ueHeight[dataIds], self.antHeight[dataIds])

        # reshape para tabela de path loss
        pathLoss = pathLoss.reshape((self.nUsers, self.nAntennas, self.nSegments), order='F')
        pathLoss = np.transpose(pathLoss, (1, 0, 2))

        # ray tracing: no MATLAB `isa(models(unique(ids)), 'RayTracing')` só é
        # verdadeiro se todos os modelos usados forem RayTracing
        usedModels = [self.pathLossModels[i] for i in np.unique(self.link2ModelId)]
        if len(usedModels) > 0 and all(isinstance(m, RayTracing) for m in usedModels):
            pathLoss = self.pathLossModels[self.link2ModelId[0]].get_pathloss(self.antennas, self.users, self.nSlots)
            pathLoss = np.reshape(pathLoss, (self.nAntennas, self.nUsers, self.nSegments), order='F')

        return pathLoss

    def get_distances(self, users, antennas, isNewSegment):
        """Distâncias 3D/2D entre todos os usuários e antenas e define wrapIndicator.

        output:
            distance3D: [nUser x nAnt x nSegment] distância 3D em m
            distance2D: [nUser x nAnt x nSegment] distância 2D (XY) em m
        Efeito colateral: users[i].wrapIndicator = [nAnt x nSeg] (0-based).
        """
        isNewSegment = np.asarray(isNewSegment, dtype=bool).ravel()
        nU, nA = self.nUsers, self.nAntennas

        # uePos: [3 x nSeg x nUser] -> [3 x 1 x nUser x 1 x nSeg]
        uePos = np.stack([_pos3(u.positionList)[:, :, 0] for u in users], axis=2)
        uePos = uePos[:, isNewSegment, :]
        nS = uePos.shape[1]
        uePos = np.transpose(uePos, (0, 2, 1))[:, None, :, None, :]

        # antPos: [3 x nSeg x nWrap x nAnt] -> [3 x nWrap x 1 x nAnt x nSeg]
        antPos = np.stack([_pos3(ant.positionList) for ant in antennas], axis=3)
        antPos = antPos[:, isNewSegment, :, :]
        antPos = np.transpose(antPos, (0, 2, 3, 1))[:, :, None, :, :]

        # [3 x nWrap x nUser x nAnt x nSeg]
        distVec = uePos - antPos
        dist3D = np.linalg.norm(distVec, axis=0)  # [nWrap x nUser x nAnt x nSeg]
        wrapIndicator = np.argmin(dist3D, axis=0)  # 0-based
        distance3D = np.take_along_axis(dist3D, wrapIndicator[None], axis=0)[0]

        dist2D = np.linalg.norm(distVec[0:2], axis=0)
        distance2D = np.take_along_axis(dist2D, wrapIndicator[None], axis=0)[0]

        wrapIndicator = wrapIndicator.reshape(nU, nA, nS)
        distance3D = distance3D.reshape(nU, nA, nS)
        distance2D = distance2D.reshape(nU, nA, nS)

        for iUser in range(nU):
            users[iUser].wrapIndicator = wrapIndicator[iUser, :, :].reshape(nA, nS)

        return distance3D, distance2D

    def set_is_los(self, blockageMap):
        """Indicador LOS/NLOS conforme losDecision de cada grupo de usuários.

        output:
            isLos: [nUsers x nAntennas x nSegments] estado LOS (0/1)
        """
        isLos = np.zeros((self.nUsers, self.nAntennas, self.nSegments))

        for actUserParams in self.userParameters:
            userIndices = np.atleast_1d(np.asarray(actUserParams.indices, dtype=int)).ravel()  # 0-based
            nUserIndices = userIndices.shape[0]

            # altura dos usuários: ordem usuário, antena, segmento (column-major)
            actUserHeight = np.stack([_pos3(self.users[i].positionList)[2, self.isNewSegment, 0]
                                      for i in userIndices], axis=0)  # [nUI x nSeg]
            actUserHeight = np.repeat(actUserHeight[:, None, :], self.nAntennas, axis=1)  # [nUI x nAnt x nSeg]
            actUserHeight = actUserHeight.ravel(order='F')

            actUserAntDistance2D = self.distance2D[userIndices, :, :].ravel(order='F')

            nModelLinks = nUserIndices * self.nAntennas * self.nSegments

            isLOSTmp = actUserParams.losDecision.get_los(
                nModelLinks, nUserIndices, self.nAntennas, self.nSegments,
                blockageMap[:, userIndices, :, :], actUserAntDistance2D, actUserHeight)

            isLos[userIndices, :, :] = np.reshape(isLOSTmp, (nUserIndices, self.nAntennas, self.nSegments),
                                                  order='F')
        return isLos

    def set_is_indoor(self):
        """Indicador indoor/outdoor conforme indoorDecision de cada grupo.

        output:
            isIndoor: [nUsers x nSlots] (0/1), 1 se o usuário está indoor
        """
        isIndoor = np.zeros((self.nUsers, self.nSlots))

        for actUserParams in self.userParameters:
            userIndices = np.atleast_1d(np.asarray(actUserParams.indices, dtype=int)).ravel()  # 0-based
            indoorDecision = actUserParams.indoorDecision
            # equivalente a switch class(...) — parameters.indoorDecision.{Geometry,Static,Random}
            decisionType = type(indoorDecision).__name__

            if decisionType == 'Geometry':
                if self.nBuilding > 0:
                    userPlacementTable = np.zeros((self.nBuilding, len(userIndices), self.nSlots), dtype=bool)
                    geometryUsers = [self.users[i] for i in userIndices]
                    for ss in range(self.nSlots):
                        if self.isNewSegment[ss]:
                            userPlacementTable[:, :, ss] = self.compute_users_to_buildings_assignment(
                                geometryUsers, ss)
                        else:
                            # usa a configuração do slot anterior
                            userPlacementTable[:, :, ss] = userPlacementTable[:, :, ss - 1]
                    isIndoorTmp = np.sum(userPlacementTable, axis=0) > 0
                else:
                    isIndoorTmp = False

            elif decisionType == 'Static':
                isIndoorTmp = indoorDecision.isIndoor

            elif decisionType == 'Random':
                indoorFirst = np.random.rand(len(userIndices), 1) > (1 - indoorDecision.indoorProbability)
                isIndoorTmp = np.tile(indoorFirst, (1, self.nSlots))

            else:
                raise RuntimeError('unknown indoorDecision type -- this should not happen...')

            isIndoor[userIndices, :] = isIndoorTmp
        return isIndoor

    # --- métodos Hidden ---
    def get_model_id(self, bsTypeList, indoorList):
        """Associa o modelo de path loss correto a cada link.

        input:
            bsTypeList: [nAnt] tipo de BS (BaseStationType, 1-based)
            indoorList: [nUsers x nSegments] (1) outdoor (2) indoor
        output:
            modelID: [nUsers*nAntennas*nSegments] ID do modelo, 0-based
        """
        indoorList = np.asarray(indoorList).reshape(self.nUsers, self.nSegments)
        indoorList = np.repeat(indoorList[:, None, :], self.nAntennas, axis=1)
        bsTypeList = np.broadcast_to(np.asarray(bsTypeList).reshape(1, -1, 1),
                                     (self.nUsers, self.nAntennas, self.nSegments))
        allModelIds = np.column_stack([bsTypeList.ravel(order='F'),
                                       indoorList.ravel(order='F'),
                                       np.asarray(self.isLos).ravel(order='F')]).astype(int)

        # configurações únicas (unique(...,'rows') no MATLAB)
        valModel, indModel = np.unique(allModelIds, axis=0, return_inverse=True)
        nBSTypes = BaseStationType.get_length()
        nIndoorTypes = Indoor.get_length()
        nLosTypes = Los.get_length()
        # sub2ind([nBS, nIndoor, nLos], b, i, l) - 1  -> 0-based
        modelID = np.ravel_multi_index((valModel[:, 0] - 1, valModel[:, 1] - 1, valModel[:, 2] - 1),
                                       (nBSTypes, nIndoorTypes, nLosTypes), order='F')
        return modelID[np.ravel(indModel)]

    def create_blockage_map_user_antennas(self):
        """Mapa de bloqueio [nAntennas x nUsers x nWalls x nSegments] (bool)."""
        blockageMap = np.zeros((self.nAntennas, self.nUsers, self.nWalls, self.nSegments), dtype=bool)

        if self.nWalls:
            iSlotSeg = np.flatnonzero(self.isNewSegment)
            for iSegment in range(self.nSegments):
                iSlot = iSlotSeg[iSegment]
                blockageMap[:, :, :, iSegment] = self.check_los_user_and_base_station(iSlot)
        return blockageMap

    def check_los_user_and_base_station(self, iSlot):
        """Mapa indicando se uma parede bloqueia o LOS usuário-antena no slot iSlot.

        output:
            blockageMap: [nAntennas x nUsers x nWalls] bool
        NOTE: os bloqueios não são replicados no wraparound; usa-se a região central.
        """
        uePos = np.zeros((3, self.nUsers))
        antennaPos = np.zeros((3, self.nAntennas))

        for iUE in range(self.nUsers):
            uePos[:, iUE] = _pos3(self.users[iUE].positionList)[:, iSlot, 0]

        for iAnt in range(self.nAntennas):
            antennaPos[:, iAnt] = _pos3(self.antennas[iAnt].positionList)[:, iSlot, 0]

        return self.check_blockages_in_los(uePos, antennaPos)

    def check_blockages_in_los(self, uePos, antPos):
        """Verifica bloqueios entre dois conjuntos de posições.

        input:
            uePos:  [3 x nUser]
            antPos: [3 x nAnt]
        output:
            blockageMap: [nAnt x nUe x nWalls] bool
        """
        uePos = np.asarray(uePos, dtype=float)
        antPos = np.asarray(antPos, dtype=float)
        nUsers = uePos.shape[1]
        nAntennas = antPos.shape[1]
        localWalls = self.walls

        normDists = np.array([np.asarray(w.normDist, dtype=float).item() for w in localWalls])  # [nWalls]
        normVecs = np.column_stack([np.asarray(w.normVec, dtype=float).ravel() for w in localWalls])  # [3 x nWalls]

        # ---- usuário e antena do mesmo lado da parede -> sem bloqueio ----
        ueDist = normVecs.T @ uePos - normDists[:, None]     # [nWalls x nUsers]
        antDist = normVecs.T @ antPos - normDists[:, None]   # [nWalls x nAnt]

        # sideIndicator: [nUsers x nAnt x nWalls]
        sideIndicator = np.sign(ueDist).T[:, None, :] != np.sign(antDist).T[None, :, :]

        # ---- prédios a considerar ----
        if len(self.buildingList) > 0:
            localBlockages = self.buildingList
            nBlockages = self.nBuilding
            radiusBuildings = np.array([b.r for b in localBlockages], dtype=float)
            buildingPos = np.vstack([[b.x for b in localBlockages], [b.y for b in localBlockages]]).astype(float)

            # vetor LOS antena -> usuário: [3 x nUsers x nAnt] -> [3 x K], K = u + nUsers*a
            losVect = uePos[:, :, None] - antPos[:, None, :]
            losVect = losVect.reshape(3, -1, order='F')

            # normal rotacionada de 90 graus: (x, y) -> (y, -x)
            nLosVect = np.zeros((2, losVect.shape[1]))
            nLosVect[1, :] = -losVect[0, :]
            nLosVect[0, :] = losVect[1, :]
            nLosVect = nLosVect / np.linalg.norm(nLosVect, axis=0)
            nLosMat = np.repeat(nLosVect[:, :, None], nBlockages, axis=2)  # [2 x K x nB]

            # vetores usuário -> centro de cada prédio
            ueMat = np.repeat(uePos[:, :, None], nAntennas, axis=2)  # [3 x nUsers x nAnt]
            ueMat = np.repeat(ueMat[0:2].reshape(2, -1, order='F')[:, :, None], nBlockages, axis=2)
            buildingMat = buildingPos[:, None, :]  # [2 x 1 x nB]
            losBuildingMat = ueMat - buildingMat
            # distância normal entre a linha LOS e o centro de cada prédio: [K x nB]
            distance = np.abs(np.sum(losBuildingMat * nLosMat, axis=0))
            buildingIndicator = (distance < radiusBuildings[None, :]).reshape(nUsers, nAntennas, -1, order='F')

            # [nUe x nAnt x nBuild] -> [nUe x nAnt x nWalls dos prédios]
            nWallPerBuilding = np.array([b.nWall for b in self.buildingList], dtype=int)
            buildingIndicator = np.repeat(buildingIndicator, nWallPerBuilding, axis=2)
            # paredes que não pertencem a prédios: True
            buildInd = np.ones(sideIndicator.shape, dtype=bool)
            buildInd[:, :, 0:int(np.sum(nWallPerBuilding))] = buildingIndicator
            indicators = sideIndicator & buildInd
        else:
            indicators = sideIndicator

        blockageMap = indicators.copy()
        # verifica de fato cada candidato a bloqueio (ordem column-major, como find)
        linIdx = np.flatnonzero(blockageMap.ravel(order='F'))
        if linIdx.size > 0:
            iUsers, iAntennas, iWalls = np.unravel_index(linIdx, blockageMap.shape, order='F')
            for iiWall in np.unique(iWalls):
                index = np.flatnonzero(iWalls == iiWall)
                actUsers = uePos[:, iUsers[index]]
                actAntennas = antPos[:, iAntennas[index]]
                collisionDecision = np.ravel(localWalls[iiWall].check_blockage(actUsers, actAntennas))
                for i in range(len(index)):
                    blockageMap[iUsers[index[i]], iAntennas[index[i]], iiWall] = collisionDecision[i]

        return np.transpose(blockageMap, (1, 0, 2)).astype(bool)

    def compute_users_to_buildings_assignment(self, geometryUser, iSlot):
        """Tabela indicando em qual prédio cada usuário está no slot iSlot.

        input:
            geometryUser: [nGeometryUser] usuários com indoorDecision.Geometry
            iSlot:        índice do slot (0-based)
        output:
            userPlacementTable: [nBuilding x nGeometryUser] bool
        """
        nGeometryUser = len(geometryUser)
        userPlacementTable = np.zeros((self.nBuilding, nGeometryUser), dtype=bool)
        uePos = np.zeros((3, nGeometryUser))

        # algoritmo assume altura fixa do prédio
        for iUE in range(nGeometryUser):
            uePos[:, iUE] = _pos3(geometryUser[iUE].positionList)[:, iSlot, 0]

        # heightIndicator [nGU x nB]: prédio mais alto que o usuário
        heights = np.array([b.height for b in self.buildingList], dtype=float)
        heightIndicator = heights[None, :] > uePos[2, :][:, None]

        # círculo em torno do centro do prédio com raio = maior dimensão
        radiusBuildings = np.array([b.r for b in self.buildingList], dtype=float)

        posBuildings = np.vstack([[b.x for b in self.buildingList], [b.y for b in self.buildingList]]).astype(float)
        # distância [nGU x nB]
        distance = np.linalg.norm(uePos[0:2, :, None] - posBuildings[:, None, :], axis=0)
        distanceIndicator = distance <= radiusBuildings[None, :]

        indicatorMap = distanceIndicator & heightIndicator

        # [usersInside, buildings] = find(indicatorMap) (ordem column-major)
        linIdx = np.flatnonzero(indicatorMap.ravel(order='F'))
        usersInside, buildings = np.unravel_index(linIdx, indicatorMap.shape, order='F')
        if buildings.size > 0:
            for iBuilding in np.unique(buildings):
                consideredUsers = usersInside[buildings == iBuilding]
                uePosToCheck = uePos[:, consideredUsers]
                insideDecision = np.asarray(self.buildingList[iBuilding].check_is_inside(uePosToCheck),
                                            dtype=bool).ravel()
                userPlacementTable[iBuilding, consideredUsers[insideDecision]] = True
        return userPlacementTable
