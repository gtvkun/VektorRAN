"""Equivalente a tools.myEcdf (Vienna 5G SL Simulator)."""
import numpy as np


def _ecdf_steps(data):
    """Reproduz o cálculo [N, edges] = histcounts(data, [sort(data); inf]) do Vienna.

    Retorna (x, y) do gráfico em escada: x = [-inf, edges(1:end-1)], y = [0, cumsum(N)/length(N)].
    """
    data = np.asarray(data, dtype=float).reshape(-1)  # vetoriza
    data = data[~np.isnan(data)]                       # remove NaNs
    edges = np.append(np.sort(data), np.inf)
    nBins = len(edges) - 1
    # histcounts: bin i = [edges(i), edges(i+1)); último bin inclui a borda direita
    idx = np.searchsorted(edges, data, side='right') - 1
    idx[idx >= nBins] = nBins - 1
    N = np.bincount(idx, minlength=nBins)[:nBins] if nBins > 0 else np.zeros(0)
    x = np.concatenate(([-np.inf], edges[:-1]))
    y = np.concatenate(([0.0], np.cumsum(N) / max(len(N), 1)))
    return x, y


def _plot_steps(x, y, ax, **kwargs):
    # matplotlib não desenha -inf: substitui pelo menor valor finito (degrau começa no 1o dado)
    x = x.copy()
    if len(x) > 1:
        x[0] = x[1]
    ax.step(x, y, where='post', **kwargs)
    ax.set_ylim([0, 1])
    ax.grid(True)


def my_ecdf(data, ax=None, **kwargs):
    """Plota a ECDF (Empirical Cumulative Distribution Function) de ``data``.

    input:
        data:   [1 x N]double valores
        kwargs: especificação de linha (padrão: linewidth=1.5, como no Vienna)
    """
    import matplotlib.pyplot as plt

    if ax is None:
        ax = plt.gca()  # equivalente ao 'hold on'
    if not kwargs:
        kwargs = {'linewidth': 1.5}
    x, y = _ecdf_steps(data)
    _plot_steps(x, y, ax, **kwargs)
