"""Equivalente a tools.templates.replaceParameters (Vienna 5G SL Simulator)."""


def replace_parameters(template_name, options):
    """Aplica as substituições de ``options`` no template e grava o resultado.

    Cada chave ``k`` é substituída no texto como ``<<k>>``. O arquivo de saída é
    ``options.outputFile`` ou, se vazio, 'test.m' (como no Vienna).
    """
    k, v = options.get_replacements()

    with open(template_name, 'r', encoding='utf-8') as f:
        new_code = f.read()

    for key, value in zip(k, v):
        new_code = new_code.replace('<<' + key + '>>', str(value))

    output_file = options.outputFile if options.outputFile else 'test.m'

    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(new_code)
