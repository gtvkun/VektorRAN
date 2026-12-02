"""Equivalente a tools.templates.Options (Vienna 5G SL Simulator)."""
from tools.hidden_handle import HiddenHandle


class Options(HiddenHandle):
    """Guarda as opções para a substituição em templates."""

    def __init__(self):
        # NOTE: no MATLAB, ``containers.Map()`` como valor padrão de propriedade é
        # compartilhado entre instâncias (handle); aqui cada instância tem o seu dict.
        self.replacements = {}
        self.outputFile = ''

    def add_replacement(self, key, value):
        self.replacements[key] = value

    def get_replacements(self):
        """Retorna (keys, values); como containers.Map, as chaves vêm ordenadas."""
        keys = sorted(self.replacements.keys())
        values = [self.replacements[k] for k in keys]
        return keys, values
