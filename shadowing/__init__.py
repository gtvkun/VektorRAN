"""Equivalente a shadowing (Vienna 5G SL Simulator).

Files
  ShadowFadingMapLinearFiltering - gera mapas de shadow fading espacialmente
                                   correlacionados por filtragem linear
"""
from .shadow_fading_map_linear_filtering import ShadowFadingMapLinearFiltering


def example():
    """Exemplo do pacote shadowing (equivalente a shadowing.example)."""
    import matplotlib.pyplot as plt

    plt.close('all')
    sizeX = 200
    sizeY = 200
    nMaps = 2
    resolution = 1
    mapCorrelation = 0.5
    meanPathloss = 0
    stdDevPathloss = 1
    alpha = 20

    lfa = ShadowFadingMapLinearFiltering(sizeX, sizeY, nMaps, resolution, mapCorrelation,
                                         meanPathloss, stdDevPathloss, alpha)
    lfa.plot_pathloss_map(0)
    lfa.plot_pathloss_map(1)
    plt.show()


__all__ = ['ShadowFadingMapLinearFiltering', 'example']
