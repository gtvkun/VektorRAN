"""Equivalente a tools.DataHash.DataHash (Vienna 5G SL Simulator).

Checksum para dados de qualquer tipo, implementado com ``hashlib``.

A serialização imita a do DataHash v4 (Jan Simon) para tipos elementares, de
modo que arrays numéricos/lógicos/char, dicts (struct) e listas (cell) geram
o mesmo fluxo de bytes que o MATLAB geraria para o equivalente:
    [nome da classe MATLAB, uint64([ndims, size])] + dados em ordem column-major
Correspondência de tipos Python -> MATLAB:
    float/np.float64 -> 'double', np.float32 -> 'single', int -> 'double',
    np.intXX/uintXX -> 'intXX'/'uintXX', bool -> 'logical', str -> 'char' (UTF-16),
    None -> [] (double 0x0), dict -> struct 1x1 (campos ordenados),
    list/tuple -> cell 1xN, array 1D -> vetor linha 1xN.
Objetos definidos pelo usuário são convertidos em struct via ``vars(obj)``
(como o ``struct(obj)`` do ConvertObject); enums pelo nome; funções por
módulo/nome/arquivo. Para tipos não cobertos usa-se ``pickle`` (o hash não é
comparável ao do MATLAB nesses casos).

Uso:
    hash = data_hash(data, {'Method': 'SHA-1', 'Format': 'hex'})
    data_hash()  -> dict com a versão e os métodos disponíveis
"""
import enum
import hashlib
import os
import pickle
import types

import numpy as np

_DTYPE_TO_CLASS = {
    np.dtype('float64'): 'double', np.dtype('float32'): 'single',
    np.dtype('complex128'): 'double', np.dtype('complex64'): 'single',
    np.dtype('int8'): 'int8', np.dtype('int16'): 'int16',
    np.dtype('int32'): 'int32', np.dtype('int64'): 'int64',
    np.dtype('uint8'): 'uint8', np.dtype('uint16'): 'uint16',
    np.dtype('uint32'): 'uint32', np.dtype('uint64'): 'uint64',
    np.dtype('bool'): 'logical',
}


class DataHashError(ValueError):
    """Erro equivalente aos identificadores 'JSimon:DataHash:*'."""


def _error(identifier, message):
    raise DataHashError('JSimon:DataHash:%s *** DataHash: %s' % (identifier, message))


def _get_opt(opt, name):
    if opt is None:
        return None
    if isinstance(opt, dict):
        return opt.get(name)
    return getattr(opt, name, None)


def _new_engine(method):
    name = method.upper().replace('-', '').lower()
    try:
        return hashlib.new(name)
    except (ValueError, TypeError):
        _error('BadInput2', 'Invalid algorithm: [%s].' % method)


def _matlab_size(arr):
    """size() do MATLAB: no mínimo 2 dims, 1D vira linha, singletons finais removidos."""
    shape = list(arr.shape)
    if len(shape) == 0:
        shape = [1, 1]
    elif len(shape) == 1:
        shape = [1, shape[0]]
    while len(shape) > 2 and shape[-1] == 1:
        shape.pop()
    return shape


def _update_header(engine, class_name, size):
    engine.update(class_name.encode('ascii'))
    engine.update(np.array([len(size)] + list(size), dtype='<u8').tobytes())


def _numeric_bytes(arr):
    flat = arr.ravel(order='F')
    if np.iscomplexobj(flat):
        real_dtype = flat.real.dtype.newbyteorder('<')
        return flat.real.astype(real_dtype).tobytes() + flat.imag.astype(real_dtype).tobytes()
    if flat.dtype == np.bool_:
        return flat.astype(np.uint8).tobytes()
    return flat.astype(flat.dtype.newbyteorder('<')).tobytes()


def _char_bytes(text):
    # CHAR do MATLAB tem 16 bits
    return text.encode('utf-16-le')


def _convert_func_handle(func):
    key = {
        'function': getattr(func, '__qualname__', getattr(func, '__name__', repr(func))),
        'module': getattr(func, '__module__', '') or '',
    }
    code = getattr(func, '__code__', None)
    file = code.co_filename if code is not None else ''
    key['file'] = file
    if file and os.path.isfile(file):
        st = os.stat(file)
        key['filebytes'] = float(st.st_size)
        key['filedate'] = float(st.st_mtime)
    return key


def _core_hash(data, engine, _depth=0):
    if _depth > 500:
        _error('RecursiveType', 'Cannot create hash for recursive data type: %s' % type(data).__name__)

    # --- conversões para tipos elementares ---------------------------------
    if data is None:
        data = np.zeros((0, 0))
    if isinstance(data, enum.Enum):
        data = data.name
    if isinstance(data, (bool, np.bool_)):
        data = np.array(bool(data))
    elif isinstance(data, (int, float, complex)) and not isinstance(data, bool):
        data = np.array(data, dtype=complex if isinstance(data, complex) else float)
    elif isinstance(data, np.generic):
        data = np.array(data)

    # --- struct -------------------------------------------------------------
    if isinstance(data, dict):
        _update_header(engine, 'struct', [1, 1])
        for field in sorted(data.keys(), key=str):
            engine.update(str(field).encode('latin-1', errors='replace'))
            _core_hash(data[field], engine, _depth + 1)
        return engine

    # --- cell ---------------------------------------------------------------
    if isinstance(data, (list, tuple)):
        _update_header(engine, 'cell', [1, len(data)])
        for item in data:
            _core_hash(item, engine, _depth + 1)
        return engine

    # --- char ---------------------------------------------------------------
    if isinstance(data, str):
        _update_header(engine, 'char', [1, len(data)] if len(data) > 0 else [0, 0])
        if len(data) > 0:
            engine.update(_char_bytes(data))
        return engine

    if isinstance(data, (bytes, bytearray)):
        data = np.frombuffer(bytes(data), dtype=np.uint8)

    # --- arrays numpy -------------------------------------------------------
    if isinstance(data, np.ndarray):
        if data.dtype.kind in ('U', 'S'):
            # array de strings -> char matrix: hash como cell
            return _core_hash(data.tolist(), engine, _depth + 1)
        if data.dtype == object:
            _update_header(engine, 'cell', _matlab_size(data))
            for item in data.ravel(order='F'):
                _core_hash(item, engine, _depth + 1)
            return engine
        class_name = _DTYPE_TO_CLASS.get(data.dtype.newbyteorder('='), str(data.dtype))
        _update_header(engine, class_name, _matlab_size(data))
        if data.size > 0:
            engine.update(_numeric_bytes(data))
        return engine

    # --- function handle ----------------------------------------------------
    if isinstance(data, (types.FunctionType, types.BuiltinFunctionType, types.MethodType)):
        return _core_hash(_convert_func_handle(data), engine, _depth + 1)

    # --- objeto com hashCode ------------------------------------------------
    hash_code = getattr(data, 'hashCode', None)
    if callable(hash_code):
        return _core_hash(str(hash_code()), engine, _depth + 1)

    # --- objeto definido pelo usuário: struct(obj) ---------------------------
    if hasattr(data, '__dict__'):
        return _core_hash(dict(vars(data)), engine, _depth + 1)
    if hasattr(data, '__slots__'):
        return _core_hash({s: getattr(data, s, None) for s in data.__slots__}, engine, _depth + 1)

    # --- fallback -----------------------------------------------------------
    try:
        blob = pickle.dumps(data, protocol=4)
    except Exception as exc:  # noqa: BLE001
        _error('BadDataType', 'Cannot create elementary array for type: %s\n  %s' % (type(data).__name__, exc))
    return _core_hash(np.frombuffer(blob, dtype=np.uint8), engine, _depth + 1)


def _base64_enc(digest):
    """Codificação base64 sem padding '=' (idêntica ao fBase64_enc do Vienna,
    inclusive o grupo extra de 6 bits zero quando o nº de bits é múltiplo de 6)."""
    pool = [chr(c) for c in list(range(65, 91)) + list(range(97, 123)) + list(range(48, 58)) + [43, 47]]
    bits = []
    for byte in digest:
        bits.extend((byte >> s) & 1 for s in range(7, -1, -1))
    bits.extend([0] * (6 - len(bits) % 6))
    out = []
    for i in range(0, len(bits), 6):
        v = 0
        for b in bits[i:i + 6]:
            v = (v << 1) | b
        out.append(pool[v])
    return ''.join(out)


def _version():
    return {
        'HashVersion': 4,
        'Date': [2016, 2, 28],
        'HashMethod': sorted(hashlib.algorithms_available),
    }


def data_hash(*args):
    """Hash = data_hash(Data, Opt)

    input:
        Data: dados de qualquer tipo (ver docstring do módulo)
        Opt:  dict/objeto opcional com
              Method: 'MD5' (padrão), 'SHA-1', 'SHA-256', 'SHA-384', 'SHA-512', ...
              Format: 'hex' (padrão), 'HEX', 'double', 'uint8', 'base64'
              Input:  'array' (padrão), 'file', 'bin', 'ascii'
    output:
        Hash: str, ou np.ndarray (double/uint8)
    Sem argumentos retorna um dict com a versão.
    """
    nArg = len(args)
    if nArg == 0:
        return _version()
    if nArg > 2:
        _error('BadNInput', '1 or 2 inputs required.')

    data = args[0]
    method = 'MD5'
    out_format = 'hex'
    is_file = False
    is_bin = False

    if nArg == 2:
        opt = args[1]
        if opt is not None and not isinstance(opt, dict) and not hasattr(opt, '__dict__'):
            _error('BadInput2', '2nd input [Opt] must be a struct.')
        if _get_opt(opt, 'Method'):
            method = str(_get_opt(opt, 'Method')).upper()
        if _get_opt(opt, 'Format'):
            out_format = _get_opt(opt, 'Format')
        input_type = _get_opt(opt, 'Input')
        if input_type:
            input_type = str(input_type)
            if input_type.lower() == 'file':
                if not isinstance(data, (str, os.PathLike)):
                    _error('CannotOpen', '1st input FileName must be a string')
                is_file = True
            elif input_type[:3].lower() == 'bin':
                if not isinstance(data, (np.ndarray, np.generic, int, float, complex, bool, str, bytes, bytearray)):
                    _error('BadDataType', '1st input must be numeric, CHAR or LOGICAL for binary input.')
                is_bin = True
            elif input_type[:3].lower() == 'asc':
                if not isinstance(data, str):
                    _error('BadDataType', '1st input must be a CHAR for the input type ASCII.')
                is_bin = True
                # uint8(char): satura em 255
                data = np.array([min(ord(c), 255) for c in data], dtype=np.uint8)

    engine = _new_engine(method)

    if is_file:
        path = os.fspath(data)
        if not os.path.exists(path):
            _error('FileNotFound', 'File not found: %s.' % path)
        try:
            with open(path, 'rb') as fid:
                chunk = 1000000
                while True:
                    block = fid.read(chunk)
                    if not block:
                        break
                    engine.update(block)
        except OSError:
            _error('CantOpenFile', 'Cannot open file: %s.' % path)
        digest = engine.digest()
    elif is_bin:
        if isinstance(data, str):
            if data:
                engine.update(_char_bytes(data))
        elif isinstance(data, (bytes, bytearray)):
            engine.update(bytes(data))
        else:
            arr = np.asarray(data)
            if arr.size > 0:
                engine.update(_numeric_bytes(arr))
        digest = engine.digest()
    else:
        try:
            engine = _core_hash(data, engine)
        except RecursionError:
            _error('RecursiveType', 'Cannot create hash for recursive data type: %s' % type(data).__name__)
        digest = engine.digest()

    if out_format == 'hex':
        return digest.hex()
    if out_format == 'HEX':
        return digest.hex().upper()
    if out_format == 'double':
        return np.frombuffer(digest, dtype=np.uint8).astype(float)
    if out_format == 'uint8':
        return np.frombuffer(digest, dtype=np.uint8).copy()
    if out_format == 'base64':
        return _base64_enc(digest)
    _error('BadOutFormat', '[Opt.Format] must be: HEX, hex, uint8, double, base64.')


# alias com o nome do Vienna
DataHash = data_hash
