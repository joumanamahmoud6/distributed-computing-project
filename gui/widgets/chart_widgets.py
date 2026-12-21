"""Reusable Matplotlib chart widgets for the Results screen.

CONNECT TO EXISTING CHARTS HERE:
All four required charts reuse the existing functions in `visualization/charts.py`
(`plot_execution_time`, `plot_speedup_efficiency`, `plot_chunk_size`,
`plot_worker_timeline`, `results_to_frame`).
"""

import matplotlib.pyplot as plt
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from PySide6.QtWidgets import QVBoxLayout, QWidget

from visualization.charts import build_results_figure


class ChartCanvasWidget(QWidget):
    """Wraps a Matplotlib Figure inside a PySide6 widget."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._fig, ax = plt.subplots(figsize=(6, 4))
        ax.text(0.5, 0.5, "No data yet. Run an experiment to see charts.",
                ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()
        self._canvas = FigureCanvas(self._fig)
        self._layout.addWidget(self._canvas)

    def set_figure(self, fig):
        """Replace the displayed Matplotlib figure."""
        if self._canvas is not None:
            self._layout.removeWidget(self._canvas)
            self._canvas.deleteLater()
        if self._fig is not None:
            plt.close(self._fig)
        self._fig = fig
        self._canvas = FigureCanvas(self._fig)
        self._layout.addWidget(self._canvas)
        self._canvas.draw()

    def show_message(self, text):
        """Display an honest empty/unavailable message."""
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.text(0.5, 0.5, text, ha="center", va="center",
                transform=ax.transAxes, wrap=True)
        ax.set_axis_off()
        self.set_figure(fig)


def build_chart_figure(chart_kind, rows):
    return build_results_figure(chart_kind, rows)
