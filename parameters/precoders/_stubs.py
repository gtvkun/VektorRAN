"""Stubs para dependências de parameters.precoders ainda não portadas.

Cada classe tenta importar a versão real (caminho previsto pelo PORTING.md);
se ainda não existir, usa uma classe mínima (STUB).
"""

try:  # pragma: no cover - depende de outros agentes
    from precoders.analog.no_analog_precoding import NoAnalogPrecoding
except ImportError:
    class NoAnalogPrecoding:
        """STUB: portar precoders.analog.NoAnalogPrecoding"""

try:  # pragma: no cover
    from network_elements.bs.antennas.antenna_array import AntennaArray
except ImportError:
    class AntennaArray:
        """STUB: portar networkElements.bs.antennas.AntennaArray"""

try:  # pragma: no cover
    from network_elements.bs.composite_basestation import CompositeBasestation
except ImportError:
    class CompositeBasestation:
        """STUB: portar networkElements.bs.CompositeBasestation"""

        subBaseStationList = []


# Constante precoders.Precoder5GDL.supportedConfigs do MATLAB.
# O port atual de precoders.Precoder5GDL só a expõe como atributo de
# instância (supported_configs); aqui a lemos sem instanciar (instanciar
# calcula todos os codebooks).
def precoder_5g_dl_supported_configs():
    """Retorna precoders.Precoder5GDL.supportedConfigs ([[nH, nV], ...])."""
    from precoders.precoder_5g_dl import Precoder5GDL
    configs = getattr(Precoder5GDL, 'supportedConfigs', None)
    if configs is None:
        configs = getattr(Precoder5GDL, 'supported_configs', None)
    if configs is None:
        # mesmo valor da constante MATLAB
        configs = [[4, 1], [6, 1], [2, 2], [3, 2]]
    return configs
