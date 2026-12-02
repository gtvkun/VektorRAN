"""Equivalente a cellManagement (Vienna 5G SL Simulator).

Files
  CellAssociation - calcula o SINR wideband e a associação de células
"""
from .cell_association import CellAssociation


def example():
    """Exemplo do pacote cellManagement (equivalente a cellManagement.example).

    Depende de simulation.ChunkConfig e networkElements.example, ainda não
    portados; usa os stubs de ``cell_management._stubs`` quando necessário.
    """
    import numpy as np
    from parameters.parameters import Parameters
    from parameters.setting.cell_association_strategy import CellAssociationStrategy
    try:
        from simulation.chunk_config import ChunkConfig
    except ImportError:
        from ._stubs import ChunkConfig
    try:
        from network_elements import example as network_elements_example
    except ImportError:
        from ._stubs import network_elements_example

    config = ChunkConfig()
    config.params = Parameters()
    config.baseStationList, config.userList, config.antennaBsMapper = network_elements_example()
    nAntennas = sum(bs.nAnt for bs in config.baseStationList)
    nUser = len(config.userList)

    nSegments = 4
    config.isNewSegment = np.ones(nSegments)
    config.params.cellAssociationStrategy = CellAssociationStrategy.maxSINR

    macroscopicFadingW = np.ones((nAntennas, nUser, nSegments))
    userNoisePowersW = np.zeros(nUser)

    maxSINRAssignment = CellAssociation(config)
    _, widebandSinrdB = maxSINRAssignment.set_cell_association_table(macroscopicFadingW, userNoisePowersW)

    print('The user is associated to the following base station in the four segments:')
    print(maxSINRAssignment.userToBSassignment)
    print('The wideband SINR is constant since the fading is the same for all antennas.')
    print(widebandSinrdB)


__all__ = ['CellAssociation', 'example']
