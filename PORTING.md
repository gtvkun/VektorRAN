# VektorRAN — convenções de portabilidade (Vienna 5G SL 1.4 → Python)

Fonte MATLAB: `D:\Projeto IEEE\5G_systemlevel-release_1.4\5G_systemlevel-release_1.4`
Objetivo da fase 1: **espelhar a estrutura do Vienna 1:1**. Melhorias vêm depois.

## Estrutura
- Cada pacote MATLAB `+nome` vira um pacote Python `nome_em_snake_case/` com `__init__.py`.
- Cada `ClasseCamel.m` vira `classe_camel.py` (snake_case), contendo a classe com o **mesmo nome** (`ClasseCamel`).
- Funções soltas (`.m` que não é classe) viram função snake_case no módulo de mesmo nome.
- `Contents.m` e `example.m` não são portados (podem virar docstring do `__init__.py`).
- `simulate.m` (raiz) → `simulate.py` na raiz do VektorRAN.

| MATLAB | Python |
|---|---|
| `+blockages` | `blockages` |
| `+cellManagement` | `cell_management` |
| `+feedback` | `feedback` |
| `+launcherFiles` | `launcher_files` |
| `+linkPerformanceModel` | `link_performance_model` |
| `+linkQualityModel` | `link_quality_model` |
| `+macroscopicPathlossModel` | `macroscopic_pathloss_model` |
| `+networkElements/+bs/+antennas` | `network_elements/bs/antennas` |
| `+networkElements/+bs/+compositeBsTyps` | `network_elements/bs/composite_bs_typs` |
| `+networkElements/+ue` | `network_elements/ue` |
| `+networkGeometry` | `network_geometry` |
| `+parameters/+xyz` | `parameters/xyz_snake` (ex.: `+losDecision` → `los_decision`) |
| `+precoders/+analog` | `precoders/analog` |
| `+scenarios` | `scenarios` |
| `+scheduler/+grouping`, `+signaling`, `+spectrumScheduler` | `scheduler/grouping`, `scheduler/signaling`, `scheduler/spectrum_scheduler` |
| `+shadowing` | `shadowing` |
| `+simulation/+results`, `+postprocessing` | `simulation/results`, `simulation/postprocessing` |
| `+smallScaleFading/+spatialConsistency` | `small_scale_fading/spatial_consistency` |
| `+tools` (+`+DataHash`, `+templates`) | `tools` (`tools/data_hash`, `tools/templates`) |
| `+trafficModels` | `traffic_models` |

## Nomes
- **Atributos/propriedades: mantêm o nome camelCase do Vienna** (`self.nTX`, `self.regionOfInterest`) — outros pacotes acessam por esses nomes.
- **Métodos: snake_case** (`checkParameters` → `check_parameters`, `getDownlinkTransmissionParameters` → `get_downlink_transmission_parameters`).
- Métodos `Static` → `@staticmethod`; construtor → `__init__`.
- Enumerações (`enumeration`) → `enum.IntEnum` (ou `enum.Enum`), mesmos nomes de membros.
- Docstring do módulo: `"""Equivalente a pacote.Classe (Vienna 5G SL Simulator)."""`. Comentários podem ser em português.

## Imports
- Rodamos sempre a partir da raiz `VektorRAN/` (ex.: `python -c "import scheduler"`).
- Dentro do mesmo pacote: import relativo (`from .precoder import Precoder`).
- Entre pacotes: import absoluto (`from parameters.setting.los import Los`).
- Dependência ainda não portada: criar classe mínima em `<pacote>/_stubs.py` (com docstring "STUB: portar X.Y") e importar de lá. **Não** criar arquivos dentro de pacotes que não são seus.
- Evitar imports circulares: se necessário, import dentro da função ou `from __future__ import annotations` + `TYPE_CHECKING`.

## Semântica MATLAB → Python (cuidado!)
- Índices: MATLAB começa em 1. Converter para 0 **de forma consistente**. Quando um valor é um *ID* guardado (ex.: `iBS`, `iUser`, índices em vetores de resultados), usar índice 0-based e comentar `# 0-based` se não for óbvio.
- `handle` class → classe Python normal (referência). Classe *value* (sem `< handle`) → cuidado com cópias: usar `copy.deepcopy` onde o MATLAB copiaria.
- `containers.Map` → `dict`. `cell` → `list`. struct → `dict` ou `types.SimpleNamespace`/dataclass.
- Arrays: `numpy`. `zeros(n,1)` → `np.zeros(n)` ou `(n,1)` conforme uso. `A'` → `A.conj().T`; `A.'` → `A.T`. `.*` → `*`; `*` matricial → `@`.
- `size(A,1)` → `A.shape[0]`; `end` → `-1`; `a:b` → `range(a-1, b)` / slices.
- Aleatoriedade: `rand/randn` → `np.random` (manter possibilidade de seed via `params`).
- `.mat` → `scipy.io.loadmat`. `parfor` → laço normal (ou `concurrent.futures` se já for o padrão do módulo).
- `error(...)` → `raise ValueError/RuntimeError`; `warning(...)` → `warnings.warn`.
- Plots → `matplotlib`, import dentro da função.

## Dependências
Python 3.12, numpy, scipy, matplotlib.
