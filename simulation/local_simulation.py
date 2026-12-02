"""Equivalente a simulation.LocalSimulation (Vienna 5G SL Simulator)."""
from __future__ import annotations

import datetime
import time
from typing import Any, Optional

import numpy as np

from .chunk_result import ChunkResult
from .chunk_simulation import ChunkSimulation
from .simulation_setup import SimulationSetup


class LocalSimulation:
    """Roda uma simulação na máquina local (sem paralelização)."""

    def __init__(self, params: Any) -> None:
        self.params = params
        self.params.check_parameters()
        self.last_console_output: datetime.datetime = datetime.datetime.now()
        self.n_slots_finished: np.ndarray = np.zeros(
            self.params.time.numberOfChunks, dtype=int
        )
        self.n_chunks_finished: int = 0

        self.simulation_result: Any = None
        self.simulation_timer: Optional[float] = None
        self.simulation_setup: Optional[SimulationSetup] = None
        self.chunk_simulation_list: list[ChunkSimulation] = []

    def setup(self) -> None:
        """Cria o setup, prepara os elementos de rede e checa compatibilidade."""
        self.simulation_timer = time.time()
        self.simulation_setup = SimulationSetup(self.params)
        self.simulation_setup.prepare_simulation()
        self.simulation_setup.check_compatibility()

    def on_report_received(self, data: tuple) -> None:
        """
        Callback chamado por cada chunk ao terminar.
        data: (i_chunk_0based, n_slots_concluídos[, chunk_finished])
        """
        i_chunk, finished_slots = data[0], data[1]
        self.n_slots_finished[i_chunk] = finished_slots

        delta = datetime.datetime.now() - self.last_console_output
        if delta.total_seconds() > self.params.maxProgressReportFrequency:
            print(
                f"Simulated {self.n_chunks_finished} of "
                f"{self.params.time.numberOfChunks} chunks and "
                f"{int(self.n_slots_finished.sum())} of "
                f"{self.params.time.nSlotsTotal} slots."
            )
            self.last_console_output = datetime.datetime.now()

    def run(self) -> None:
        """Roda a simulação para todos os chunks, sequencialmente."""
        n_chunks = self.params.time.numberOfChunks
        chunk_result_list: list[Optional[ChunkResult]] = [None] * n_chunks

        def send_report(data: tuple) -> None:
            self.on_report_received(data)

        for ii in range(n_chunks):
            print(f"simulating chunk {ii}...")
            chunk_sim = ChunkSimulation(self.simulation_setup.chunkConfigList[ii])
            self.chunk_simulation_list.append(chunk_sim)
            chunk_result_list[ii] = chunk_sim.run_simulation(send_report)
            self.n_chunks_finished = ii + 1

        # pós-processamento (combina resultados dos chunks)
        self.simulation_result = self.params.postprocessor.combine_results(
            chunk_result_list
        )
        sim_time = time.time() - self.simulation_timer
        print(f"Simulation done. (elapsed time: {sim_time:.0f} s)")
        self.simulation_result.simulationTime = sim_time