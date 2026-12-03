"""CSV reports and notebook tables using Python's standard library."""
import csv
from html import escape
from numbers import Real


def read_rows(path):
    with open(path, newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def numeric_columns(path):
    rows = read_rows(path)
    return {key: [float(row[key]) for row in rows] for key in rows[0]} if rows else {}


def write_comparison(results, path):
    columns = ['model'] + list(next(iter(results.values())))
    with open(path, 'w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows({'model': name, **metrics} for name, metrics in results.items())


def display_table(rows, columns=None):
    """Display escaped HTML with the same notebook table structure as before."""
    from IPython.display import HTML, display
    rows = list(rows)
    if not rows:
        print('No rows to display.')
        return
    columns = list(columns or rows[0].keys())

    def format_value(key, value):
        if isinstance(value, str):
            try:
                value = float(value)
            except ValueError:
                return value
        if isinstance(value, Real) and not isinstance(value, bool):
            if any(word in key for word in ('accuracy', 'top3', 'invalid_rate')):
                return f'{value:.2%}'
            if key.endswith(('parameters', 'epochs', 'epoch', 'positions')) or key in ('epoch', 'step'):
                return f'{value:,.0f}'
            if key.endswith(('seconds', 'hours')):
                return f'{value:.2f}'
            return f'{value:.4g}'
        return str(value)

    header = ''.join(f'<th scope="col">{escape(str(key))}</th>' for key in columns)
    body = ''.join('<tr>' + ''.join(
        f'<td>{escape(format_value(key, row.get(key, "")))}</td>' for key in columns
    ) + '</tr>' for row in rows)
    display(HTML(f'<table><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table>'))
