"""Equivalente ao pacote macroscopicPathlossModel (Vienna 5G SL Simulator).

Funções de cálculo de path loss.

see also parameters.pathlossParameters, parameters.PathlossModelContainer,
macroscopic_pathloss_model.PathLossManagement

Arquivos:
  Fixed              - sempre retorna o path loss fixo em dB
  FreeSpace          - path loss de espaço livre
  Indoor             - path loss indoor, 3GPP TR 25.952 V5.2.0
  PathlossModel      - superclasse de todos os modelos
  Rural              - área rural (3GPP TS 36.942 4.5.3)
  Urban              - área urbana veicular (3GPP TS 36.942 4.5.2)
  Cost231            - COST-Hata (abstrata)
  Cost231Hata        - COST-Hata (abstrata)
  Cost231Indoor      - COST 231 Indoor (TR 25.952 5.1.1)
  Cost231WI          - COST 231 Walfisch-Ikegami (abstrata)
  PathLossManagement - gerenciamento de todos os modelos
  RayTracing         - ray tracer do MATLAB (não portado: depende de toolbox)
  RuralMacro5G       - RMa, TR 38.901
  StreetCanyon       - UMi Street Canyon LOS, TR 38.901
  StreetCanyonNLOS   - UMi Street Canyon NLOS, TR 38.901
  SuburbanMacroCost  - macro suburbano COST-Hata
  Super3D            - TR 36.873 V12.0.0 (abstrata)
  UrbanMacro3D       - UMa 3D, TR 36.873
  UrbanMacro5G       - UMa, TR 38.901
  UrbanMacroCost     - macro urbano COST-Hata
  UrbanMicro3D       - UMi 3D, TR 36.873
  UrbanMicroCost     - UMi COST 231 WI (TR 125 996)
"""
from .pathloss_model import PathlossModel
from .free_space import FreeSpace
from .fixed import Fixed
from .rural import Rural
from .urban import Urban
from .cost231 import Cost231
from .cost231_hata import Cost231Hata
from .cost231_indoor import Cost231Indoor
from .cost231_wi import Cost231WI
from .indoor import Indoor
from .suburban_macro_cost import SuburbanMacroCost
from .urban_macro_cost import UrbanMacroCost
from .urban_micro_cost import UrbanMicroCost
from .rural_macro_5g import RuralMacro5G
from .street_canyon import StreetCanyon
from .street_canyon_nlos import StreetCanyonNLOS
from .super_3d import Super3D
from .urban_macro_3d import UrbanMacro3D
from .urban_macro_5g import UrbanMacro5G
from .urban_micro_3d import UrbanMicro3D
from .ray_tracing import RayTracing
from .path_loss_management import PathLossManagement

__all__ = [
    'PathlossModel', 'FreeSpace', 'Fixed', 'Rural', 'Urban', 'Cost231', 'Cost231Hata', 'Cost231Indoor',
    'Cost231WI', 'Indoor', 'SuburbanMacroCost', 'UrbanMacroCost', 'UrbanMicroCost', 'RuralMacro5G',
    'StreetCanyon', 'StreetCanyonNLOS', 'Super3D', 'UrbanMacro3D', 'UrbanMacro5G', 'UrbanMicro3D',
    'RayTracing', 'PathLossManagement',
]
