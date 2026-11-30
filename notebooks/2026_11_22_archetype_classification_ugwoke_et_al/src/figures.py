"""Draw a table of counts as shares of each row, the way the papers draw a confusion matrix."""

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.axes import Axes

DARK_CELL_SHARE = 60


def draw_row_shares(
    counts: pd.DataFrame,
    axis: Axes,
    row_label: str,
    column_label: str
    )-> None:
    shares = 100*counts.div(counts.sum(axis = 1), axis = 0)
    axis.imshow(
        shares.to_numpy(),
        cmap = "Blues",
        vmin = 0,
        vmax = 100,
        aspect = "auto"
    )
    n_rows = len(shares.index)
    n_columns = len(shares.columns)
    for row in range(0, n_rows):
        for column in range(0, n_columns):
            share = shares.iat[row, column]
            text_color = "black"
            if(share > DARK_CELL_SHARE):
                text_color = "white"
            axis.text(
                x = column,
                y = row,
                s = f"{round(share)}%\n({counts.iat[row, column]})",
                ha = "center",
                va = "center",
                fontsize = 7,
                color = text_color
            )
    axis.set_xticks(
        ticks = range(0, n_columns),
        labels = counts.columns,
        rotation = 45,
        ha = "right"
    )
    axis.set_yticks(
        ticks = range(0, n_rows),
        labels = counts.index
    )
    axis.set_xlabel(column_label)
    axis.set_ylabel(row_label)
    plt.setp(axis.spines.values(), visible = False)
