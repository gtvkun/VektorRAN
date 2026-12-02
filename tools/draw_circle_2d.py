"""Equivalente a tools.drawCircle2D (Vienna 5G SL Simulator)."""


def draw_circle_2d(center, r, ax=None, **kwargs):
    """Desenha um círculo em ``center`` com raio ``r``.

    input:
        center: [1x2]double posição do círculo
        r:      [1x1]double raio
        ax:     eixo matplotlib (padrão: plt.gca())
        kwargs: opções adicionais (matplotlib.patches.Circle), equivalente ao varargin do rectangle
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    if ax is None:
        ax = plt.gca()
    kwargs.setdefault('fill', False)
    circle = Circle((center[0], center[1]), r, **kwargs)
    ax.add_patch(circle)
    return circle


