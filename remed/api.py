"""Public ReMED API. The maintenance boundary has no benchmark dependencies."""
from copy import deepcopy
from contextlib import closing

from .ablations import Unguarded, notes, prune
from .graph import Graph, cols
from .observations import capture, connect


def schema_sql(snapshot):
    """Create the empty SQLite schema used for EXPLAIN on a local snapshot."""
    with closing(connect(snapshot)) as db:
        ddl = db.execute(
            "SELECT sql FROM sqlite_schema WHERE type IN ('table','view') "
            "AND name NOT LIKE 'sqlite_%' AND sql IS NOT NULL ORDER BY type, rowid"
        )
        return "\n".join(sql.rstrip().rstrip(";") + ";" for (sql,) in ddl)


def maintain(bank, current, ddl, *, variant="remed", version="current"):
    """Return (successful rewrites, diagnostics). Omissions stay explicit.

    Use the same write-time bank for every variant. In the full-table setting,
    expand projections only after collecting the original, bounded witnesses.
    """
    variants = {"remed", "shared", "local", "no_witness", "no_conflict",
                "table_pruned", "field_notes"}
    if variant not in variants:
        raise ValueError(f"Unknown variant {variant}")
    prepared = deepcopy(bank)
    for entry in prepared["entries"].values():
        for slot in entry["slots"]:
            if variant == "no_witness":
                slot["witnesses"] = []
                slot["scoped"] = False
            if variant in ("remed", "table_pruned"):
                columns = cols(prepared["schema"][slot["table"]])
                slot["fields"] = {name: ["output"] for name in columns}
                for row in slot["witnesses"]:
                    for name in columns:
                        row.setdefault(name, None)

    cls = Unguarded if variant == "no_conflict" else Graph
    graph = cls(version, prepared, current, ddl)
    try:
        pool, trace = graph.apply(share=variant != "local")
        info = {"unsupported": bank["unsupported"], "trace": trace}
        if variant == "field_notes":
            info["notes"] = notes(graph, bank, pool)
        if variant == "table_pruned":
            pool, info["fallback"] = prune(graph, bank, pool, trace)
        return pool, info
    finally:
        graph.close()
