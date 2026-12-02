"""Equivalente a smallScaleFading.examplePDP (Vienna 5G SL Simulator)."""
import numpy as np

from ._stubs import dB_to


def example_pdp():
    """Plota o perfil de potência-atraso (PDP) do modelo pedestre B (PedB)."""
    import matplotlib.pyplot as plt

    plt.stem(np.array([0, 200, 800, 1200, 2300, 3700]) * 1e-3,
             dB_to([0, -0.9, -4.9, -8, -7.8, -23.9]))
    plt.grid(True, which='both')
    plt.minorticks_on()
    plt.xlabel(r'time in $\mu$s')
    plt.ylabel('Power in W')
    plt.title('Power Delay Profile PedB')
