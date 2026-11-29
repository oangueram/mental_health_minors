"""
Reader for the official INE record designs (dr_ESdE*_2023.xlsx).

Used for two things:
  1. Knowing, variable by variable, which codes mean non-response
     ("No sabe", "No contesta", "No consta") instead of guessing with heuristics.
  2. Getting the official description of each variable and its values (to label charts).
"""
import os
import re
from functools import lru_cache

import pandas as pd

MISSING_DESC_RE = re.compile(
    r"^\s*(no sabe|no contesta|no consta|no sabe\s*/\s*no contesta|ns\s*/\s*nc)\s*$",
    re.IGNORECASE,
)


def _parse_design(path):
    """Return (variable_info, code_tables) from a record-design file."""
    xls = pd.ExcelFile(path)

    design = pd.read_excel(path, sheet_name="Diseño", header=1, dtype=str)
    design = design[design["Variable"].notna()]
    variables = {}
    for _, row in design.iterrows():
        var = str(row["Variable"]).strip()
        if var.startswith("***") or var.startswith("("):
            continue
        variables[var] = {
            "dictionary": str(row["Diccionario de la variable"]).strip()
            if pd.notna(row["Diccionario de la variable"]) else "",
            "description": " ".join(str(row["Descripción"]).split())
            if pd.notna(row["Descripción"]) else "",
        }

    tables = {}
    for sheet in xls.sheet_names[1:]:
        raw = pd.read_excel(path, sheet_name=sheet, header=None, dtype=str)
        current = None
        for _, r in raw.iterrows():
            c0, c1, c2 = r[0], r[1], r[2]
            # Table header: dictionary name in column 0 and variable list in column 2
            if isinstance(c0, str) and isinstance(c2, str) and "Variables" not in c2 and c0 != "Código":
                current = c0.strip()
                tables[current] = {}
                continue
            if current is None or not isinstance(c0, str) or c0 == "Código":
                continue
            tables[current][c0.strip()] = c1.strip() if isinstance(c1, str) else ""
    return variables, tables


@lru_cache(maxsize=None)
def load_codebook(data_dir):
    """
    Return a dict {variable: {"description", "values", "missing_codes"}}
    combining the child and household record designs.
    """
    codebook = {}
    for fname, source in [("dr_ESdEmenor_2023.xlsx", "menor"), ("dr_ESdEhogar_2023.xlsx", "hogar")]:
        path = os.path.join(data_dir, fname)
        if not os.path.exists(path):
            raise FileNotFoundError(f"Record design not found: {path}")
        variables, tables = _parse_design(path)
        for var, info in variables.items():
            values = tables.get(info["dictionary"], {})
            missing = set()
            labels = {}
            for code, desc in values.items():
                try:
                    num = int(code)
                except ValueError:
                    continue
                if MISSING_DESC_RE.match(desc):
                    missing.add(num)
                else:
                    labels[num] = desc
            # If a variable exists in both files (e.g. CCAA), the child-file entry is kept
            codebook.setdefault(var, {
                "source": source,
                "description": info["description"],
                "dictionary": info["dictionary"],
                "values": labels,
                "missing_codes": missing,
            })
    return codebook


def is_yes_no(entry):
    """Yes(1)/No(2) variables from the TSINO / TSINOC dictionaries."""
    return entry["dictionary"] in {"TSINO", "TSINOC"}
