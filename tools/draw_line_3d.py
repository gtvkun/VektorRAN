"""Equivalente a tools.drawLine3D (Vienna 5G SL Simulator)."""


def draw_line_3d(pos1, pos2, color, ax=None):
    """Desenha uma linha 3D de pos1 a pos2 com a cor ``color``.

    ``ax`` deve ser um eixo 3D (projection='3d'); se None, usa o eixo 3D atual
    ou cria um na figura atual.
    """
    import matplotlib.pyplot as plt

    if ax is None:
        fig = plt.gcf()
        if fig.axes and getattr(fig.axes[-1], 'name', '') == '3d':
            ax = fig.axes[-1]
        else:
            ax = fig.add_subplot(projection='3d')
    ax.plot([pos1[0], pos2[0]], [pos1[1], pos2[1]], [pos1[2], pos2[2]], color=color)


