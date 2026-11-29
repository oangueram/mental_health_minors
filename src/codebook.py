"""
Lectura dels dissenys de registre oficials de l'INE (dr_ESdE*_2023.xlsx).

Serveix per a dues coses:
  1. Saber, variable per variable, quins codis són de no-resposta
     ("No sabe", "No contesta", "No consta"), en lloc d'endevinar-ho amb heurístiques.
  2. Tenir la descripció oficial de cada variable i els seus valors (per etiquetar gràfics).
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
    """Retorna (info_variables, taules_de_codis) d'un fitxer de disseny de registre."""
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
            # Capçalera d'una taula: nom del diccionari a la col. 0 i variables a la col. 2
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
    Retorna un diccionari {variable: {"description", "values", "missing_codes"}}
    combinant el disseny del menor i el de la llar.
    """
    codebook = {}
    for fname, source in [("dr_ESdEmenor_2023.xlsx", "menor"), ("dr_ESdEhogar_2023.xlsx", "hogar")]:
        path = os.path.join(data_dir, fname)
        if not os.path.exists(path):
            raise FileNotFoundError(f"No s'ha trobat el disseny de registre {path}")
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
            # Si la variable ja existeix (p. ex. CCAA a tots dos fitxers) es queda la del menor
            codebook.setdefault(var, {
                "source": source,
                "description": info["description"],
                "dictionary": info["dictionary"],
                "values": labels,
                "missing_codes": missing,
            })
    return codebook


def is_yes_no(entry):
    """Variables Sí(1)/No(2) dels diccionaris TSINO / TSINOC."""
    return entry["dictionary"] in {"TSINO", "TSINOC"}
