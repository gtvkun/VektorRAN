"""Equivalente a tools.HiddenHandle (Vienna 5G SL Simulator).

No MATLAB é uma classe ``handle`` com os métodos de handle ocultos. Em Python
todo objeto já tem semântica de referência, então resta apenas o método
``copy`` (cópia "profunda" de propriedades que também são HiddenHandle).
"""
import copy as _copy
import enum

import numpy as np

from .find_attr_value import find_attr_value


class HiddenHandle:
    """Classe base de referência com método ``copy`` estilo Vienna."""

    def copy(self):
        """Cria uma cópia do objeto.

        Propriedades que são objetos com método ``copy`` (exceto enumerações)
        são copiadas recursivamente (inclusive listas desses objetos). As
        demais são atribuídas diretamente; arrays numpy são copiados para
        emular a semântica de valor do MATLAB. Propriedades "protegidas"
        (``_x``) não são copiadas aqui; se a classe definir
        ``copy_private(old)``, ele é chamado como no Vienna (copyPrivate).
        """
        # no MATLAB: feval(class(obj)) -> construtor sem argumentos; aqui
        # não chamamos __init__ (construtores Python geralmente exigem argumentos)
        cls = type(self)
        new = cls.__new__(cls)

        private_set_properties = find_attr_value(self, 'SetAccess', 'protected')
        use_private_copy = len(private_set_properties) > 0 and hasattr(new, 'copy_private')

        all_properties = list(vars(self).keys())
        if use_private_copy:
            p = [name for name in all_properties if name not in private_set_properties]
        else:
            p = all_properties

        for name in p:
            value = getattr(self, name)
            if isinstance(value, enum.Enum):
                setattr(new, name, value)
            elif isinstance(value, HiddenHandle) or (
                    hasattr(value, 'copy') and callable(value.copy)
                    and not isinstance(value, (np.ndarray, list, dict, set, np.generic))):
                setattr(new, name, value.copy())
            elif isinstance(value, list) and len(value) > 0 and all(
                    isinstance(v, HiddenHandle) for v in value):
                setattr(new, name, [v.copy() for v in value])
            elif isinstance(value, np.ndarray):
                setattr(new, name, value.copy())
            else:
                setattr(new, name, value)

        if use_private_copy:
            new.copy_private(self)
        return new

    def __deepcopy__(self, memo):
        # deepcopy padrão (útil para quem precisar de cópia completa)
        cls = type(self)
        new = cls.__new__(cls)
        memo[id(self)] = new
        for k, v in vars(self).items():
            setattr(new, k, _copy.deepcopy(v, memo))
        return new
