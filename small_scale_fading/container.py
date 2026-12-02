"""Equivalente a smallScaleFading.Container (Vienna 5G SL Simulator).

Camada de abstração para os diferentes tipos de traces de canal
(PDP, Quadriga, TR 38.901).
"""
from parameters.setting.channel_model import ChannelModel

from ._utils import as_list
from .pdp_container import PDPcontainer
from .quadriga_container import QuadrigaContainer, check_quadriga_src
from .tr38901_container import TR38901Container


class Container:
    def __init__(self, chunkConfig, antennas, users, pathlossManager):
        self.pdpContainer = None
        self.quadrigaContainer = None
        self.tr38901Container = None

        # modelos de canal usados nesta simulação
        channelModels = sorted(set(int(u.channelModel) for u in as_list(chunkConfig.userList)))

        if any(cm == ChannelModel.Quadriga for cm in channelModels):
            # verifica os fontes do Quadriga
            if not check_quadriga_src():
                raise RuntimeError('Please download the Quadriga Channel Model and put the '
                                   'quadriga_src folder in the main directory.')
            self.quadrigaContainer = QuadrigaContainer(chunkConfig)
            self.quadrigaContainer.calculate_channel_matrix()  # pré-calcula

        if any(cm == ChannelModel.TR38901 for cm in channelModels):
            self.tr38901Container = TR38901Container(chunkConfig, pathlossManager)
            self.tr38901Container.calculate_channel_matrix(chunkConfig)

        # se nem todos usam Quadriga e nem todos usam TR38901, inicializa os modelos PDP
        if (not all(cm == ChannelModel.Quadriga for cm in channelModels)
                and not all(cm == ChannelModel.TR38901 for cm in channelModels)):
            self.pdpContainer = PDPcontainer()
            self.pdpContainer.set_PDPcontainer(chunkConfig.params,
                                               chunkConfig.params.transmissionParameters.DL.resourceGrid)
            self.pdpContainer.load_channel_traces(antennas, users)

    def get_channel_DL(self, user, antennaList, iSlot):
        """Canal de downlink de um usuário para todas as antenas num slot.

        input:
            user:        networkElements.ue.User
            antennaList: lista de antenas
            iSlot:       índice do slot (0-based)
        output:
            H_array: lista [nAntennas] de SimpleNamespace(H=[nRX x nTXelements x nTimeSamples x nFreqSamples])
        """
        if user.channelModel == ChannelModel.Quadriga:
            return self.quadrigaContainer.get_channel_for_all_antennas(user, antennaList, iSlot)
        elif user.channelModel == ChannelModel.TR38901:
            return self.tr38901Container.get_channel_for_all_antennas(user, antennaList, iSlot)
        else:  # modelo baseado em PDP
            return self.pdpContainer.get_channel_for_all_antennas(user, antennaList, iSlot)
