"""Equivalente a tools.myEccdf (Vienna 5G SL Simulator)."""
from .my_ecdf import _ecdf_steps, _plot_steps


def my_eccdf(data, ax=None, **kwargs):
    """Plota a ECCDF (Empirical Complementary Cumulative Distribution Function) de ``data``.

    input:
        data:   [1 x N]double valores
        kwargs: especificação de linha
    """
    import matplotlib.pyplot as plt

    if ax is None:
        ax = plt.gca()  # equivalente ao 'hold on'
    x, y = _ecdf_steps(data)
    _plot_steps(x, 1 - y, ax, **kwargs)
