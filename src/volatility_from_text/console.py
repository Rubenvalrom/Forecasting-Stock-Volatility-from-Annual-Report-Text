from pathlib import Path

import pandas as pd
from rich.console import Console
from rich.table import Table

console = Console()


def print_saved(n_rows: int, name: str, path: Path) -> None:
    """
    Print the confirmation message of a saved table.

    Parameters
    ----------
    n_rows : int
        Rows of the saved table.
    name : str
        What each row is, in plural (e.g. "filings").
    path : pathlib.Path
        File where the table was saved.
    """
    console.print(f"[green]✓[/green] {n_rows} {name} -> {path}")


def print_table(df: pd.DataFrame, title: str, decimals: int = 4) -> None:
    """
    Print a DataFrame as a formatted table in the terminal.

    Parameters
    ----------
    df : pandas.DataFrame
        Table to print, with its index as the first columns.
    title : str
        Title shown above the table.
    decimals : int
        Decimals of the float values.
    """
    n_index = df.index.nlevels
    df = df.reset_index()

    table = Table(header_style="bold cyan")

    # Index columns to the left, values to the right
    for i, col in enumerate(df.columns):
        table.add_column(str(col), justify="left" if i < n_index else "right")

    for row in df.itertuples(index=False):
        cells = []
        for value in row:
            cells.append(f"{value:.{decimals}f}" if isinstance(value, float) else str(value))
        table.add_row(*cells)

    # Title outside the table: inside, it wraps to the width of the narrow tables
    console.print(f"[bold]{title}[/bold]")
    console.print(table)
