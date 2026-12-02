"""Equivalente a tools.templates (Vienna 5G SL Simulator).

Files
  Options           - guarda as opções de substituição em templates
  replaceParameters - aplica as substituições de Options em um template
"""
from .options import Options
from .replace_parameters import replace_parameters

__all__ = ['Options', 'replace_parameters']
