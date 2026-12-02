"""Equivalente ao pacote networkGeometry (Vienna 5G SL Simulator).

Distribuições espaciais de elementos de rede. Cada classe recebe uma
região (parameters.regionOfInterest.Region) e parâmetros de grade
(objeto ou dict) e retorna, via ``get_locations()``, um SimpleNamespace
com ``locationMatrix`` [2 x nPositions] (ou [3 x nPositions]).

Classes: NodeDistribution, HexagonalGrid, HexGridRing, UniformDistribution,
InterferenceRegionUniform, ClusteredDistribution, GaussCluster,
UniformCluster, ManhattanGrid, RectangularGrid, PredefinedPositions,
OnBuildings, MovementFunctions.
"""
from .node_distribution import NodeDistribution
from .hexagonal_grid import HexagonalGrid
from .hex_grid_ring import HexGridRing
from .uniform_distribution import UniformDistribution
from .interference_region_uniform import InterferenceRegionUniform
from .clustered_distribution import ClusteredDistribution
from .gauss_cluster import GaussCluster
from .uniform_cluster import UniformCluster
from .manhattan_grid import ManhattanGrid
from .rectangular_grid import RectangularGrid
from .predefined_positions import PredefinedPositions
from .on_buildings import OnBuildings
from .movement_functions import MovementFunctions
from .example_movement import example_movement

__all__ = [
    'NodeDistribution', 'HexagonalGrid', 'HexGridRing', 'UniformDistribution',
    'InterferenceRegionUniform', 'ClusteredDistribution', 'GaussCluster',
    'UniformCluster', 'ManhattanGrid', 'RectangularGrid', 'PredefinedPositions',
    'OnBuildings', 'MovementFunctions', 'example_movement',
]
