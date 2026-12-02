"""Equivalente a tools.getPackageDependencies (Vienna 5G SL Simulator).

No MATLAB é um script que lista os toolboxes dos quais o simulador depende e
gera ``dependencies.csv``. O equivalente Python analisa (via ``ast``) todos os
.py do projeto (exceto a pasta ``tests``) e lista as importações de pacotes
externos (nem da biblioteca padrão, nem do próprio projeto), gravando
``dependencies.csv`` com as colunas ``function \\t file \\t line``.
"""
import ast
import os
import sys


def _top_level_project_modules(root):
    names = set()
    for entry in os.listdir(root):
        path = os.path.join(root, entry)
        if entry.endswith('.py'):
            names.add(entry[:-3])
        elif os.path.isdir(path) and os.path.isfile(os.path.join(path, '__init__.py')):
            names.add(entry)
    return names


def get_package_dependencies(root='.', output_file='dependencies.csv'):
    """Gera a lista de dependências externas e grava em ``output_file``.

    output:
        results: list[dict] com chaves 'function', 'file', 'line'
    """
    root = os.path.abspath(root)
    stdlib = set(getattr(sys, 'stdlib_module_names', ())) | set(sys.builtin_module_names)
    project = _top_level_project_modules(root)
    parent = os.path.dirname(root)

    results = []
    for folder, _dirs, files in os.walk(root):
        for file_name in files:
            if not file_name.endswith('.py'):
                continue
            full = os.path.join(folder, file_name)
            if 'tests' in full:  # exclui arquivos da pasta tests
                continue
            try:
                with open(full, 'r', encoding='utf-8') as f:
                    tree = ast.parse(f.read(), filename=full)
            except (SyntaxError, UnicodeDecodeError):
                continue
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    mods = [(alias.name, node.lineno) for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    mods = [(node.module + '.' + alias.name, node.lineno) for alias in node.names]
                else:
                    continue
                for name, line in mods:
                    top = name.split('.')[0]
                    if top in stdlib or top in project:
                        continue
                    results.append({'function': name,
                                    'file': full.replace(parent, ''),
                                    'line': line})

    with open(output_file, 'w', encoding='utf-8') as fid:
        fid.write('function \t file \t line\n')
        for r in results:
            fid.write('%s \t %s \t %d\n' % (r['function'], r['file'], r['line']))
    return results


if __name__ == '__main__':
    get_package_dependencies()
