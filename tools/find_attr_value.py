"""Equivalente a tools.findAttrValue (Vienna 5G SL Simulator).

No MATLAB, consulta os atributos de propriedades via metaclass (ex.: SetAccess =
'protected'). Python não possui esses atributos; usamos a convenção de nomes:
  - 'protected' -> atributos com um underscore inicial (``_x``)
  - 'private'   -> atributos com name mangling (``_Classe__x``)
  - 'public'    -> atributos sem underscore inicial
Para atributos lógicos ('Constant', 'Hidden', 'Dependent', ...) devolve,
respectivamente, atributos de classe em MAIÚSCULAS, protegidos (``_x``) e
properties Python.
"""

_ACCESS_ATTRS = ('SetAccess', 'GetAccess', 'Access')
_LOGICAL_ATTRS = ('Constant', 'Hidden', 'Dependent', 'Abstract', 'Transient')


def _property_names(obj):
    cls = obj if isinstance(obj, type) else type(obj)
    names = []
    if not isinstance(obj, type):
        names.extend(vars(obj).keys() if hasattr(obj, '__dict__') else [])
    for klass in cls.__mro__:
        for name, val in vars(klass).items():
            if name.startswith('__') and name.endswith('__'):
                continue
            if isinstance(val, property) or not callable(val) and not isinstance(val, (staticmethod, classmethod)):
                if name not in names:
                    names.append(name)
    return names, cls


def _access_of(name, cls):
    for klass in cls.__mro__:
        if name.startswith('_' + klass.__name__ + '__'):
            return 'private'
    if name.startswith('_'):
        return 'protected'
    return 'public'


def find_attr_value(obj, attr_name, *varargin):
    """Lista os nomes das propriedades de ``obj`` cujo atributo ``attr_name`` casa.

    input:
        obj:       objeto ou classe (ou nome 'modulo.Classe')
        attr_name: nome do atributo ('SetAccess', 'Constant', ...)
        varargin:  valor buscado (ex.: 'protected') para atributos não lógicos
    output:
        cl_out: list[str] nomes das propriedades
    """
    if isinstance(obj, str):
        import importlib
        module_name, class_name = obj.rsplit('.', 1)
        obj = getattr(importlib.import_module(module_name), class_name)

    names, cls = _property_names(obj)
    cl_out = []
    if attr_name in _ACCESS_ATTRS:
        value = varargin[0] if varargin else 'public'
        for name in names:
            if _access_of(name, cls) == value:
                cl_out.append(name)
    elif attr_name in _LOGICAL_ATTRS:
        for name in names:
            if attr_name == 'Constant' and name.isupper():
                cl_out.append(name)
            elif attr_name == 'Hidden' and _access_of(name, cls) != 'public':
                cl_out.append(name)
            elif attr_name == 'Dependent' and isinstance(getattr(cls, name, None), property):
                cl_out.append(name)
    else:
        raise ValueError('Not a valid attribute name')
    return cl_out
