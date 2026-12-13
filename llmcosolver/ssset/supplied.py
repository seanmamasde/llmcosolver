"""Read one explicit Salem-Spencer witness in the original coordinate system."""

import gzip
import json
from pathlib import Path

from extremal import load_witnesses

from .width_search import checked


def supplied_case(path):
    path = Path(path)
    if path.suffix == ".parquet":
        document = None
    else:
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt") as stream:
            if ".jsonl" in path.suffixes:
                first = next((line for line in stream if line.strip()), "")
                if not first:
                    raise ValueError("empty witness input")
                document = json.loads(first)
                if isinstance(document, dict) and (
                    "solution" in document or document.get("record") == "instance"
                ):
                    document = None
                elif any(line.strip() for line in stream):
                    raise ValueError("supply a single starting set")
            else:
                document = json.load(stream)
    if document is None:
        witnesses = iter(load_witnesses("salem_spencer", path, verify=True))
        row = next(witnesses)
        if next(witnesses, None) is not None:
            raise ValueError("supply a single starting set")
        values = row["solution"]
        identifier = row.get("id", "input")
    elif isinstance(document, list):
        values, identifier = document, "input"
    elif isinstance(document, dict) and ("root" in document or "A" in document):
        values = document["root"] if "root" in document else document["A"]
        if "k" in document and (
            type(document["k"]) is not int
            or not isinstance(values, list)
            or document["k"] != len(values)
        ):
            raise ValueError(
                "declared cardinality differs from the supplied coordinates"
            )
        identifier = document.get("id", "input")
    else:
        raise ValueError(
            "expected one coordinate array, a root/A object, or a primary witness record"
        )
    if not isinstance(values, list):
        raise TypeError("coordinates must be an array of integers")
    return {"id": identifier, "family": "supplied", "root": list(checked(values))}
