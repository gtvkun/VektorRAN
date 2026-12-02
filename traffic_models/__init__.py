"""Equivalente ao pacote +trafficModels (Vienna 5G SL Simulator).

Este pacote contém todos os modelos de tráfego para geração de pacotes dos
usuários.

Arquivos:
    DataPacket       - cria pacotes de dados adicionados ao buffer
    PacketProcessing - superclasse de todos os modelos de tráfego
    FullBuffer       - simulações full buffer
    ConstantRate     - pacotes de tamanho e taxa de chegada fixos
    FTP              - File Transfer Protocol
    HTTP             - web-browsing (Hypertext Transfer Protocol)
    VideoStreaming   - streaming de vídeo
    Gaming           - jogos em tempo real
    VoIP             - voz sobre IP

Nota: ``iSlot``/``initialTime``/``generationTime`` são *instantes de tempo*
em slots (como no MATLAB, o primeiro slot é 1) e não índices de array; por
isso não foram convertidos para 0-based. O ``id`` dos pacotes também segue
a contagem do Vienna (1, 2, ...).
"""
from .data_packet import DataPacket
from .packet_processing import PacketProcessing
from .full_buffer import FullBuffer
from .constant_rate import ConstantRate
from .ftp import FTP
from .http import HTTP
from .video_streaming import VideoStreaming
from .gaming import Gaming
from .vo_ip import VoIP

__all__ = [
    "DataPacket",
    "PacketProcessing",
    "FullBuffer",
    "ConstantRate",
    "FTP",
    "HTTP",
    "VideoStreaming",
    "Gaming",
    "VoIP",
]
