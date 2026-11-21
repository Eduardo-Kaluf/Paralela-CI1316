"""Renders a table as a PNG image (used for the report instead of Markdown)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HEADER_COLOR = "#E6E6E6"
FONT_SIZE = 10


def save_table_png(path, title, header, rows, footnotes=None):
    """header: column labels (the first one labels the row-label column).
    rows: list of lists of strings, each starting with its row label.
    title and footnotes are accepted for compatibility but not drawn: the
    report adds the title as a LaTeX caption, and the image is cropped to the
    table itself so it has no blank borders."""
    n_cols = len(header)

    # Size each column by its longest line of text so nothing gets clipped.
    def longest_line(text):
        return max(len(line) for line in str(text).split("\n"))

    col_chars = [max(longest_line(header[c]), *(longest_line(r[c]) for r in rows)) for c in range(n_cols)]
    widths = [0.1 * chars + 0.4 for chars in col_chars]
    header_lines = max(len(str(h).split("\n")) for h in header)

    fig_width = max(sum(widths), 4.0)
    fig_height = 0.3 * (len(rows) + header_lines) + 0.6
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    ax.axis("off")

    table = ax.table(cellText=rows, colLabels=header, cellLoc="center", loc="upper center",
                     colWidths=[w / fig_width for w in widths])
    table.auto_set_font_size(False)
    table.set_fontsize(FONT_SIZE)
    table.scale(1, 1.35)

    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#999999")
        if row == 0:
            cell.set_facecolor(HEADER_COLOR)
            cell.set_text_props(weight="bold")
            cell.set_height(cell.get_height() * header_lines)
        elif col == 0:
            cell.set_text_props(weight="bold")

    # Crop to the table's own bounding box (not the whole axes), with a small pad.
    fig.canvas.draw()
    box = table.get_window_extent(fig.canvas.get_renderer()).transformed(fig.dpi_scale_trans.inverted())
    fig.savefig(path, dpi=200, bbox_inches=box.padded(0.03))
    plt.close(fig)
