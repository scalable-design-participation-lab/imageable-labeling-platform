"""Draw a table of counts as shares of each row, the way the paper draws its confusion matrix."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes


def draw_row_shares(counts: pd.DataFrame, axis: Axes, row_label: str, column_label: str) -> None:
    shares = 100*counts.div(counts.sum(axis=1), axis=0)
    axis.imshow(shares.to_numpy(), cmap="Blues", vmin=0, vmax=100)
    for (row, column), share in np.ndenumerate(shares.to_numpy()):
        text_color = "white" if share > 60 else "black"
        axis.text(column, row, f"{share:.0f}%\n({counts.iat[row, column]})", ha="center", va="center", fontsize=7, color=text_color)
    axis.set_xticks(range(len(counts.columns)), counts.columns, rotation=45, ha="right")
    axis.set_yticks(range(len(counts.index)), counts.index)
    axis.set_xlabel(column_label)
    axis.set_ylabel(row_label)
    plt.setp(axis.spines.values(), visible=False)
