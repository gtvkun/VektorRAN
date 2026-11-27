"""
Stubs para simulation.* (classes que ainda não portamos).

NÃO IMPLEMENTAM COMPORTAMENTO REAL. Existem apenas para permitir
importar local_simulation.py e parallel_simulation.py enquanto portamos
as dependências reais.
"""


class SimulationSetup:
    """Placeholder de simulation.SimulationSetup."""
    chunkConfigList: list = []

    def __init__(self, params) -> None:
        self.params = params

    def prepare_simulation(self) -> None:
        raise NotImplementedError("Portar simulation.SimulationSetup.prepareSimulation.")

    def check_compatibility(self) -> None:
        raise NotImplementedError("Portar simulation.SimulationSetup.checkCompatibility.")


class ChunkSimulation:
    """Placeholder de simulation.ChunkSimulation."""

    def __init__(self, chunk_config) -> None:
        self.chunk_config = chunk_config

    def run_simulation(self, report_callback):
        raise NotImplementedError("Portar simulation.ChunkSimulation.runSimulation.")


class ChunkResult:
    """Placeholder de simulation.ChunkResult."""
    pass