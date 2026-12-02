"""Equivalente a simulation.SimulationSetup (Vienna 5G SL Simulator).

Índices (0-based): os índices passados a ``set_indices(first, last)`` dos
parâmetros (usuários, BSs, prédios, paredes, cidades) são 0-based e
inclusivos (equivalente a ``firstIndex:lastIndex`` do MATLAB menos 1).
``user.id`` e os ids das antenas também são 0-based.
"""
from __future__ import annotations

import warnings
from typing import Any, Optional

import numpy as np

from parameters.setting.channel_model import ChannelModel
from parameters.setting.interference import Interference

from ._stubs import AnalogPrecoderSuperclass, AntennaBsMapper, InterNumerologyInterference, PDPcontainer
from ._utils import as_list, copy_handle, dl, isempty
from .chunk_config import ChunkConfig


def _is_channel_model(value: Any, member: ChannelModel) -> bool:
    """Compara um channelModel (enum, int ou string) com um membro de ChannelModel."""
    if isinstance(value, str):
        return value == member.name
    try:
        return int(value) == int(member)
    except (TypeError, ValueError):
        return getattr(value, "name", None) == member.name


class SimulationSetup:
    """Prepara a simulação: cria elementos de rede e geometria, inicializa
    traces de small scale fading e distribui as informações aos chunks."""

    def __init__(self, params: Any) -> None:
        # parameters.Parameters
        self.params: Any = params
        # [nChunks] lista de ChunkConfig
        self.chunkConfigList: list[ChunkConfig] = []
        # [nChunks x nSlotsPerChunk] tempo absoluto de cada slot
        self.timeMatrix: Optional[np.ndarray] = None
        # listas de elementos da simulação
        self.buildingList: list = []
        self.wallBlockageList: list = []
        self.baseStationList: list = []
        self.userList: list = []
        self.streetSystemList: list = []
        # tools.AntennaBsMapper
        self.antennaBsMapper: Any = None
        # linkQualityModel.InterNumerologyInterference
        self.iniFactors: Any = None

    # ------------------------------------------------------------------
    # públicos
    # ------------------------------------------------------------------
    def check_compatibility(self) -> None:
        """Verifica se os parâmetros são compatíveis com os elementos gerados."""
        params = self.params

        # número de antenas de transmissão / precoder
        # (depois da geração, pois usuários clusterizados podem adicionar femtos)
        for bs_parameters in params.baseStationParameters.values():
            created_bs = [self.baseStationList[i] for i in bs_parameters.indices]
            is_valid = dl(bs_parameters.precoder).check_config(
                params.transmissionParameters["DL"], params.schedulerParameters, created_bs)
            if not is_valid:
                warnings.warn(
                    "warn:invalidSetting - The number of transmit antennas/precoder combination "
                    "set might be invalid.")

        # nTXelements do precoder analógico (só existe após criar as antenas)
        AnalogPrecoderSuperclass.check_config_static(self.baseStationList)

        # alturas das antenas
        if params.regionOfInterest.zSpan == 0:
            antennas = [ant for bs in self.baseStationList for ant in bs.antennaList]
            if any(np.any(np.asarray(ant.positionList)[2, ...] != 0) for ant in antennas):
                warnings.warn(
                    "warn:ROIsize - Some NEs are placed higher than the height of the ROI. "
                    "This might not produce the expected results.")

    def prepare_simulation(self) -> None:
        """Cria a rede e inicializa os traces.

        NOTE: a ordem de criação não deve ser alterada (dependências).
        """
        self._create_cities_and_buildings()
        self._create_wall_blockages()
        self._create_users()
        self._create_base_stations()

        # modelos de canal atribuídos aos usuários
        channel_models = []
        for user in self.userList:
            channel_models += as_list(user.channelModel)
        uses_quadriga = any(_is_channel_model(cm, ChannelModel.Quadriga) for cm in channel_models)
        uses_tr38901 = any(_is_channel_model(cm, ChannelModel.TR38901) for cm in channel_models)

        if not (uses_quadriga or uses_tr38901):
            # inicializa os traces de small scale fading
            self.create_small_scale_traces()

        # fatores de interferência inter-numerologia
        self.iniFactors = InterNumerologyInterference(
            self.params.transmissionParameters["DL"].resourceGrid,
            np.array([u.numerology for u in self.userList]),
            self.params.iniOversampling)

        # lista de ChunkConfig
        self.chunkConfigList = self.get_chunk_configs()

    def get_chunk_configs(self) -> list[ChunkConfig]:
        """Retorna o ChunkConfig de cada chunk (após prepare_simulation)."""
        params = self.params
        n_chunks = params.time.numberOfChunks
        slots_per_chunk = params.time.slotsPerChunk
        chunk_config_list: list[ChunkConfig] = []

        for i_chunk in range(n_chunks):
            cfg = ChunkConfig()

            # constantes para toda a simulação
            cfg.chunkId = i_chunk  # 0-based
            cfg.params = params
            cfg.buildingList = self.buildingList
            cfg.wallBlockageList = self.wallBlockageList
            cfg.streetSystemList = self.streetSystemList
            cfg.antennaBsMapper = self.antennaBsMapper
            cfg.iniFactors = self.iniFactors

            # número de regiões de wraparound
            if cfg.params.regionOfInterest.interference == Interference.wraparound:
                n_wrap = 9
            else:
                n_wrap = 1

            # máscara de tempo do chunk atual
            time_mask = np.zeros(n_chunks * slots_per_chunk, dtype=bool)
            time_mask[i_chunk * slots_per_chunk:(i_chunk + 1) * slots_per_chunk] = True

            # remove posições não relevantes para este chunk
            # NOTE: uma lista nova por chunk (no MATLAB o array de handles é copiado na atribuição)
            reduced_base_station_list = []
            for bs in self.baseStationList:
                reduced_bs = copy_handle(bs)
                for aa, antenna in enumerate(bs.antennaList):
                    pos = np.asarray(antenna.positionList)
                    pos3 = pos.reshape(pos.shape[0], pos.shape[1], -1)
                    selected = pos3[:, time_mask, :]
                    if n_wrap == 1 and pos.ndim == 2:
                        # MATLAB descarta a dimensão singleton final
                        selected = selected.reshape(3, slots_per_chunk)
                    else:
                        selected = selected.reshape(3, slots_per_chunk, n_wrap)
                    reduced_bs.antennaList[aa].positionList = selected
                reduced_base_station_list.append(reduced_bs)
            cfg.baseStationList = reduced_base_station_list

            reduced_user_list = []
            for user in self.userList:
                reduced_user = copy_handle(user)
                reduced_user.positionList = np.asarray(user.positionList)[:, time_mask]
                reduced_user.isInROI = np.asarray(user.isInROI).ravel()[time_mask]
                reduced_user_list.append(reduced_user)
            cfg.userList = reduced_user_list

            chunk_config_list.append(cfg)

        return chunk_config_list

    def create_small_scale_traces(self) -> None:
        """Cria e salva todos os traces necessários, para não regenerá-los nos chunks."""
        pdp_container = PDPcontainer()
        pdp_container.set_pdp_container(self.params, self.params.transmissionParameters["DL"].resourceGrid)
        antennas = [ant for bs in self.baseStationList for ant in bs.antennaList]
        pdp_container.generate_traces(antennas, self.userList)
        # não precisa mais recalcular
        self.params.smallScaleParameters.regenerateChannelTrace = False

    # ------------------------------------------------------------------
    # protegidos
    # ------------------------------------------------------------------
    def _create_cities_and_buildings(self) -> None:
        """Cria cidades (prédios + ruas) e prédios a partir dos parâmetros.

        NOTE: cidades e prédios são criados juntos para uma indexação
        consistente da lista geral de prédios.
        """
        params = self.params

        # ---- cidades ----
        buildings_index = 0  # próximo índice livre (0-based)
        for cc, (city_key, city_parameter) in enumerate(list(params.cityParameters.items())):
            new_city = city_parameter.createCityFunction(city_parameter, params)

            new_buildings = as_list(new_city.buildings)
            new_street_system = new_city.streetSystem

            # sistema de ruas
            self.streetSystemList = self.streetSystemList + as_list(new_street_system)
            params.streetNameToIndexMapping[city_key] = cc  # 0-based

            # prédios desta cidade
            first_index = buildings_index
            for building in new_buildings:
                buildings_index += 1
                self.buildingList.append(building)
            last_index = buildings_index - 1

            city_parameter.set_indices(first_index, last_index)
            params.cityParameters[city_key] = city_parameter

        # ---- prédios ----
        for building_key, building_placement_parameter in list(params.buildingParameters.items()):
            new_buildings = as_list(building_placement_parameter.createBuildingsFunction(
                building_placement_parameter, params))

            # mesmo índice usado para as cidades
            first_index = buildings_index
            for building in new_buildings:
                buildings_index += 1
                self.buildingList.append(building)
            last_index = buildings_index - 1

            building_placement_parameter.set_indices(first_index, last_index)
            params.buildingParameters[building_key] = building_placement_parameter

    def _create_wall_blockages(self) -> None:
        """Cria as paredes definidas em parameters.wallParameters."""
        params = self.params
        wall_index = 0
        for wall_key, wall_placement_parameter in list(params.wallParameters.items()):
            new_walls = as_list(wall_placement_parameter.createWallFunction(wall_placement_parameter, params))

            first_index = wall_index
            for wall in new_walls:
                wall_index += 1
                self.wallBlockageList.append(wall)
            last_index = wall_index - 1

            wall_placement_parameter.set_indices(first_index, last_index)
            params.wallParameters[wall_key] = wall_placement_parameter

    def _create_users(self) -> None:
        """Cria os usuários definidos em parameters.userParameters."""
        params = self.params
        user_index = 0
        global_id = 0  # 0-based

        for user_key, user_placement_parameter in list(params.userParameters.items()):
            new_users = as_list(user_placement_parameter.createUsersFunction(
                user_placement_parameter, params, self))

            user_placement_parameter.movement.movementFunction(new_users, user_placement_parameter, params)

            for user in new_users:
                user.set_generic_parameters(user_placement_parameter, params)

            first_index = user_index
            for user in new_users:
                user_index += 1
                user.id = global_id
                global_id += 1
            last_index = user_index - 1

            user_placement_parameter.set_indices(first_index, last_index)
            params.userParameters[user_key] = user_placement_parameter

            self.userList = self.userList + new_users

    def _create_base_stations(self) -> None:
        """Cria as estações base (com antenas e precoders) de parameters.baseStationParameters."""
        params = self.params
        bs_index = 0

        for bs_key, bs_placement_parameter in list(params.baseStationParameters.items()):
            new_bs = as_list(bs_placement_parameter.create_base_stations(params, self.buildingList))

            first_index = bs_index
            for bs in new_bs:
                bs_index += 1
                self.baseStationList.append(bs)
            last_index = bs_index - 1
            bs_placement_parameter.set_indices(first_index, last_index)

            params.baseStationParameters[bs_key] = bs_placement_parameter

        if isempty(self.baseStationList):
            raise RuntimeError("SIMULATIONSETUP:noBS - No BS was generated, please check your scenario!")

        # antennaBsMapper e ids das antenas (0-based)
        self.antennaBsMapper = AntennaBsMapper(self.baseStationList)
        for i_bs, bs in enumerate(self.baseStationList):
            ids = np.asarray(self.antennaBsMapper.get_global_antenna_indices(i_bs)).ravel()
            for i_antenna, antenna in enumerate(bs.antennaList):
                antenna.id = int(ids[i_antenna])
