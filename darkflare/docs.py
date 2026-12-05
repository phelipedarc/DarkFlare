"""Documentation helpers: Markdown tables from the declared model parameters."""

import astropy.units as u

from .models import get_model


def _fmt(q):
    if q is None:
        return "—"
    unit = "" if q.unit == u.one else " " + q.unit.to_string("unicode")
    return f"{q.value:g}{unit}"


def parameter_table(model):
    """Markdown table of a model's parameters (name, unit, default, prior, description)."""
    if isinstance(model, str):
        model = get_model(model)
    rows = ["| Parameter | Unit | Default | Prior | Description |", "|---|---|---|---|---|"]
    for p in model.all_parameters:
        pr = p.prior
        if pr is None:
            prior = "—"
        elif pr.kind == "fixed":
            prior = "fixed"
        else:
            prior = f"{pr.kind} [{_fmt(pr.low)}, {_fmt(pr.high)}]"
        unit = p.unit.to_string("unicode") if p.unit != u.one else "—"
        rows.append(f"| `{p.name}` | {unit} | {_fmt(p.default)} | {prior} | {p.description} |")
    return "\n".join(rows)
