"""Equivalente a simulation.ParallelSimulation (Vienna 5G SL Simulator).

O parfor do MATLAB é substituído por concurrent.futures.ProcessPoolExecutor.
As mesmas restrições valem: os objetos enviados ao worker precisam ser
picklable (equivalente ao "sliced variables" do parfor), e não há estado
compartilhado entre workers.
"""
from __future__ import annotations

import datetime
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any, Optional

import numpy as np

from .chunk_result import ChunkResult
from .chunk_simulation import ChunkSimulation
from .simulation_setup import SimulationSetup


def _run_chunk(chunk_config: Any, slots_per_chunk: int) -> tuple[Any, int]:
    """Worker: roda um chunk isoladamente e retorna (resultado, n_slots)."""
    chunk_sim = ChunkSimulation(chunk_config)
    result = chunk_sim.run_simulation(lambda data: None)
    return result, slots_per_chunk


class ParallelSimulation:
    """Roda simulações paralelizadas (equivalente a parfor)."""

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

    def setup(self) -> None:
        self.simulation_timer = time.time()
        self.simulation_setup = SimulationSetup(self.params)
        self.simulation_setup.prepare_simulation()
        self.simulation_setup.check_compatibility()

    def _report_progress(self) -> None:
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
        n_chunks = self.params.time.numberOfChunks
        slots_per_chunk = self.params.time.slotsPerChunk
        chunk_result_list: list[Optional[ChunkResult]] = [None] * n_chunks

        # O parfor do MATLAB usa DataQueue para reportar progresso.
        # Em Python, as_completed já fornece os resultados conforme chegam,
        # então o "chunkFinished" flag é implícito.
        with ProcessPoolExecutor() as executor:
            futures = {
                executor.submit(
                    _run_chunk,
                    self.simulation_setup.chunkConfigList[ii],
                    slots_per_chunk,
                ): ii
                for ii in range(n_chunks)
            }
            for future in as_completed(futures):
                ii = futures[future]
                result, n_slots = future.result()
                chunk_result_list[ii] = result
                self.n_slots_finished[ii] = n_slots
                self.n_chunks_finished += 1
                self._report_progress()

        self.simulation_result = self.params.postprocessor.combine_results(
            chunk_result_list
        )
        sim_time = time.time() - self.simulation_timer
        print(f"Simulation done. (elapsed time: {sim_time:.0f} s)")
        self.simulation_result.simulationTime = sim_time