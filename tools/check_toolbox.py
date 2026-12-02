"""Equivalente a tools.checkToolbox (Vienna 5G SL Simulator).

No MATLAB verifica se um toolbox está instalado (via ``ver``). O equivalente
Python verifica se um pacote/módulo está instalado e importável.
"""
import importlib.util


def check_toolbox(toolbox_name: str) -> bool:
    """Retorna True se o pacote Python ``toolbox_name`` estiver disponível.

    input:
        toolbox_name: []string nome do pacote (ex.: 'scipy')
    output:
        isInstalled:  [1x1]logical
    """
    try:
        return importlib.util.find_spec(toolbox_name) is not None
    except (ImportError, ValueError):
        return False
