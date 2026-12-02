"""Equivalente a tools.DataHash (Vienna 5G SL Simulator).

Files
  DataHash - checksum para dados de qualquer tipo (implementado com hashlib)
"""
from .data_hash import data_hash, DataHash, DataHashError

__all__ = ['data_hash', 'DataHash', 'DataHashError']
