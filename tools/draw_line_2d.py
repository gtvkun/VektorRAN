"""Equivalente a tools.drawLine2D (Vienna 5G SL Simulator)."""


def draw_line_2d(pos1, pos2, color, ax=None):
    """Desenha uma linha 2D de pos1 a pos2 com a cor ``color``; retorna o handle (Line2D)."""
    import matplotlib.pyplot as plt

    if ax is None:
        ax = plt.gca()
    plthandle = ax.plot([pos1[0], pos2[0]], [pos1[1], pos2[1]], color=color)
    return plthandle[0]


