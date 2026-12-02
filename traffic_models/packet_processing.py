"""Equivalente a trafficModels.PacketProcessing (Vienna 5G SL Simulator)."""
from __future__ import annotations

import math

import numpy as np

from ._distributions import matlab_mod
from .data_packet import DataPacket


class PacketProcessing:
    """Superclasse de todos os modelos de tráfego.

    Contém as funcionalidades de geração e transmissão de pacotes de acordo
    com o estado dos modelos de tráfego. Nesta classe é criado um buffer que
    contém os pacotes de dados; cada pacote está associado ao usuário ao qual
    pertence.

    see also traffic_models.DataPacket, traffic_models.ConstantRate,
    traffic_models.FullBuffer, traffic_models.FTP, traffic_models.HTTP,
    traffic_models.VideoStreaming, traffic_models.Gaming, traffic_models.VoIP
    """

    def __init__(self) -> None:
        # buffer de pacotes [1 x nPackets] traffic_models.DataPacket
        self.packetBuffer: list[DataPacket] = []
        # contador de pacotes no buffer (id do próximo pacote, começa em 1)
        self.packetCounter: int = 1
        # número de bits não transmitidos no buffer
        self.nBitsQueue: float = 0
        # restrição de atraso para o scheduler QoS aware
        # inteiro positivo para tráfego em tempo real, Inf caso contrário
        self.delayConstraint: float = math.inf

    @property
    def isActive(self) -> bool:
        """Um modelo de tráfego é ativo se há ao menos um bit na fila."""
        return self.nBitsQueue > 0

    def check_new_packet(self, bits: float, numofSlots: float, iSlot: float,
                         initialTime: float) -> None:
        """Verifica se um novo pacote deve ser gerado no slot atual.

        Se necessário, um novo pacote é adicionado ao buffer.

        input:
            bits:        tamanho do pacote
            numofSlots:  número de slots necessários para gerar novo pacote
            iSlot:       instante do slot atual (1-based como no Vienna)
            initialTime: instante inicial para geração de pacotes
        """
        # verifica se o slot atual é igual ao instante inicial ou a um
        # múltiplo do número de slots somado ao instante inicial
        if iSlot == initialTime or not matlab_mod(iSlot - initialTime, numofSlots):
            # adiciona pacote ao buffer
            packet_to_add = DataPacket(bits, iSlot, self.packetCounter)
            self.packetBuffer.append(packet_to_add)

            # atualiza número de bits na fila
            self.nBitsQueue = self.nBitsQueue + bits

            # bits restantes do pacote = tamanho do pacote
            # (MATLAB: packetBuffer(packetCounter) -> índice 0-based packetCounter-1)
            self.packetBuffer[self.packetCounter - 1].set_left_bits(bits)

            # incrementa contador de pacotes
            self.packetCounter = self.packetCounter + 1

    def get_buffer_state(self) -> tuple[int, np.ndarray, np.ndarray]:
        """Estado do buffer.

        output:
            bufferedPackets: número de pacotes
            bufferedBits:    [nPackets] bits restantes em cada pacote
            generationSlot:  [nPackets] slot de geração de cada pacote
        """
        buffered_packets = len(self.packetBuffer)
        buffered_bits = np.zeros(buffered_packets)
        generation_slot = np.zeros(buffered_packets)
        for i, packet in enumerate(self.packetBuffer):
            buffered_bits[i] = packet.get_left_bits()
            generation_slot[i] = packet.get_generation_slot()
        return buffered_packets, buffered_bits, generation_slot

    def update_after_transmit(self, sentBits: float, iSlot: float) -> None:
        """Atualiza bits restantes e instantes de sucesso após transmissão.

        Pacotes transmitidos são mantidos no buffer, pois a limpeza do buffer
        é feita ao final da simulação de um chunk.

        input:
            sentBits: número de bits transmitidos no slot atual
            iSlot:    instante do slot atual
        """
        buffered_packets, buffered_bits, _ = self.get_buffer_state()

        if buffered_packets:
            # índice (0-based) do pacote mais antigo ainda não transmitido
            non_zero = np.flatnonzero(buffered_bits)
            if non_zero.size:  # MATLAB: find(...,1) vazio -> nada acontece
                i_oldest = int(non_zero[0])

                # bits restantes do pacote mais antigo após a transmissão
                bits_after = buffered_bits[i_oldest] - sentBits

                if bits_after > 0:
                    self.packetBuffer[i_oldest].set_left_bits(bits_after)
                elif bits_after == 0:
                    self.packetBuffer[i_oldest].set_left_bits(bits_after)
                    self.packetBuffer[i_oldest].set_success_slot(iSlot)
                elif bits_after < 0:
                    # carrega os bits negativos para os próximos pacotes
                    initial = i_oldest
                    # MATLAB (1-based): length(bufferedBits) > iOldestPacket
                    while bits_after < 0 and len(buffered_bits) > i_oldest + 1:
                        i_oldest = i_oldest + 1
                        bits_after = buffered_bits[i_oldest] + bits_after

                    # pacotes transmitidos completamente: bits restantes 0 e
                    # instante de sucesso = slot atual
                    last = i_oldest - 1
                    if bits_after > 0:
                        for i in range(initial, last + 1):
                            self.packetBuffer[i].set_left_bits(0)
                            self.packetBuffer[i].set_success_slot(iSlot)
                        self.packetBuffer[i_oldest].set_left_bits(bits_after)
                    else:
                        for k in range(initial, len(self.packetBuffer)):
                            self.packetBuffer[k].set_left_bits(0)
                            self.packetBuffer[k].set_success_slot(iSlot)

        # atualiza número de bits na fila
        self.nBitsQueue = self.nBitsQueue - sentBits

        # zera se mais bits foram enviados do que havia na fila
        self.nBitsQueue = self.nBitsQueue if self.nBitsQueue > 0 else 0

    def get_transmission_latency(self) -> np.ndarray:
        """Latência de transmissão dos pacotes.

        Diferença entre o instante de sucesso e o de geração. Para tornar a
        simulação mais realista, 1 slot de latência é somado.

        output:
            latency: [nPackets] latência de transmissão dos pacotes
        """
        latency = np.zeros(len(self.packetBuffer))
        for p, packet in enumerate(self.packetBuffer):
            latency[p] = packet.get_success_slot() - packet.get_generation_slot()
        return latency + 1
