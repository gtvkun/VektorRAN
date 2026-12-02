"""Equivalente a tools (Vienna 5G SL Simulator).

Pacotes
  data_hash  (+DataHash)  - checksum de dados arbitrários
  templates  (+templates) - substituição de parâmetros em templates
Arquivos
  AntennaBsMapper        - mapeia índices globais de antenas para índices locais
  checkToolbox           - verifica se um pacote está instalado
  dBto / todB            - conversões dB <-> linear
  drawCircle2D           - desenha um círculo
  drawLine2D/drawLine3D  - desenham linhas
  findAttrValue          - lista propriedades com determinado atributo
  getAngle3D             - ângulos entre duas posições
  getPackageDependencies - lista dependências externas
  HiddenHandle           - classe base com método copy
  jainFairness           - índice de justiça de Jain
  MiesmAverager          - SINR efetivo via MIESM
  myColors               - cores RGB
  myEcdf / myEccdf       - gráficos de ECDF / ECCDF
  wrapAngleTo180/360     - normalização de ângulos
"""
from .db_to import db_to, dBto
from .to_db import to_db, todB
from .wrap_angle_to180 import wrap_angle_to180
from .wrap_angle_to360 import wrap_angle_to360
from .check_toolbox import check_toolbox
from .jain_fairness import jain_fairness
from .get_angle_3d import get_angle_3d
from .draw_circle_2d import draw_circle_2d
from .draw_line_2d import draw_line_2d
from .draw_line_3d import draw_line_3d
from .my_colors import myColors
from .my_ecdf import my_ecdf
from .my_eccdf import my_eccdf
from .find_attr_value import find_attr_value
from .hidden_handle import HiddenHandle
from .antenna_bs_mapper import AntennaBsMapper
from .miesm_averager import MiesmAverager
from .get_package_dependencies import get_package_dependencies
