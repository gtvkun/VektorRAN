"""Resolução de dependências dos cenários.

As classes de ``parameters.*`` (basestation, user, pathloss_parameters,
los_decision, ...), ``simulation.postprocessing`` e ``tools`` estão sendo
portadas em paralelo. ``get_class`` procura a implementação real e, se ela
ainda não existir (ou falhar ao importar), retorna o stub de
``scenarios._stubs`` emitindo um aviso.

A resolução é feita em tempo de execução (quando o cenário é chamado), de
modo que os cenários passam a usar as classes reais assim que elas forem
portadas, sem alterar este pacote.
"""
from __future__ import annotations

import importlib
import inspect
import pkgutil
import warnings
from functools import lru_cache
from typing import Any

from . import _stubs


def _is_own(obj: Any, package_name: str) -> bool:
    """Objeto definido no próprio pacote (e não num ``_stubs`` dele)."""
    module = getattr(obj, "__module__", "") or ""
    if "._stubs" in module or module.endswith("_stubs"):
        return False
    return module == package_name or module.startswith(package_name + ".")


@lru_cache(maxsize=None)
def _find_real(package_name: str, name: str) -> Any:
    try:
        package = importlib.import_module(package_name)
    except Exception:  # pacote ainda não existe / quebrado
        return None

    candidate = getattr(package, name, None)
    if candidate is not None and _is_own(candidate, package_name):
        return candidate

    path = getattr(package, "__path__", None)
    if path is None:
        return None
    for module_info in pkgutil.iter_modules(path):
        if module_info.ispkg or module_info.name.startswith("_"):
            continue
        full_name = f"{package_name}.{module_info.name}"
        try:
            module = importlib.import_module(full_name)
        except Exception:
            continue
        candidate = getattr(module, name, None)
        if candidate is not None and _is_own(candidate, package_name) and (
            inspect.isclass(candidate) or callable(candidate)
        ):
            return candidate
    return None


@lru_cache(maxsize=None)
def get_class(package_name: str, name: str) -> Any:
    """Retorna ``package_name.<...>.name`` real ou o stub correspondente.

    input:
        package_name: pacote Python (ex.: ``"parameters.user"``)
        name:         nome Vienna da classe/função (ex.: ``"Poisson2D"``)
    """
    real = _find_real(package_name, name)
    if real is not None:
        return real
    stub = _stubs.STUBS.get((package_name, name))
    if stub is None:
        raise ImportError(f"{package_name}.{name} não encontrado e sem stub.")
    warnings.warn(
        f"scenarios: usando STUB para {package_name}.{name} (ainda não portado).",
        stacklevel=2,
    )
    return stub


def new(package_name: str, name: str, *args: Any) -> Any:
    """Instancia ``package_name.name(*args)`` (MATLAB: ``pacote.Classe``)."""
    return get_class(package_name, name)(*args)


# ---------------------------------------------------------------------------
# Auxiliares para estruturas cujo formato Python depende do port
# ---------------------------------------------------------------------------
def set_pathloss_model(params: Any, bs_type: Any, indoor: Any, los: Any, model: Any) -> None:
    """MATLAB: ``params.pathlossModelContainer.modelMap{bs, indoor, los} = model``.

    Em ``parameters.PathlossModelContainer`` o ``modelMap`` é um dict
    indexado pela tupla ``(BaseStationType, Indoor, Los)``.
    """
    params.pathlossModelContainer.modelMap[(bs_type, indoor, los)] = model


def get_pathloss_model(params: Any, bs_type: Any, indoor: Any, los: Any) -> Any:
    """MATLAB: ``params.pathlossModelContainer.modelMap{bs, indoor, los}``."""
    return params.pathlossModelContainer.modelMap[(bs_type, indoor, los)]


def set_dl_precoder(bs_params: Any, precoder: Any) -> None:
    """MATLAB: ``bsParams.precoder.DL = precoder`` (struct -> namespace/dict)."""
    if isinstance(bs_params.precoder, dict):
        bs_params.precoder["DL"] = precoder
    else:
        bs_params.precoder.DL = precoder


def set_tech_precoder(technology_precoder: Any, technology: Any, precoder: Any) -> None:
    """MATLAB: ``precoderTechnology.setTechPrecoder(technology, precoder)``."""
    method = getattr(technology_precoder, "set_tech_precoder", None)
    if method is None:
        method = getattr(technology_precoder, "setTechPrecoder")
    method(technology, precoder)


def check_toolbox(name: str) -> bool:
    """MATLAB: ``tools.checkToolbox(name)``."""
    for func_name in ("check_toolbox", "checkToolbox"):
        real = _find_real("tools", func_name)
        if real is not None:
            return bool(real(name))
    return bool(get_class("tools", "check_toolbox")(name))
