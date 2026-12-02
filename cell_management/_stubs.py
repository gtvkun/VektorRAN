"""Stubs para dependências de cell_management ainda não portadas."""


class ChunkConfig:
    """STUB: portar simulation.ChunkConfig"""

    def __init__(self):
        self.params = None
        self.baseStationList = []
        self.userList = []
        self.antennaBsMapper = None
        self.isNewSegment = []


def network_elements_example():
    """STUB: portar networkElements.example"""
    raise NotImplementedError('STUB: portar networkElements.example')
