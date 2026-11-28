"""Rewrite the primary .scmpra objects to canonical (schema version 2) column names, in place.

Only column names, column order, integer count dtypes and members.json's
schema_version change. Part filenames, part count and row order are preserved,
because pointer-mode orthos reference individual part files by absolute path.
Safe to rerun: canonical parts are counted and skipped.

    python migrate_primary.py --dry-run   # print the column mapping per object
    python migrate_primary.py             # rewrite and verify
"""
import argparse
import json
import multiprocessing
import os
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

SHARED = Path("/nfs/roberts/project/pi_skr2/shared")
HERE = Path(__file__).resolve().parent
N_WORKERS = int(os.environ.get("SLURM_CPUS_PER_TASK", 1))

# Small objects first; the 229-part Cohen table last.
# takeshi_scmpra_umiwise.scmpra is deliberately absent: the takeshi_* orthos hold
# a pickled Dask graph that reads its part files with the legacy column names,
# so that object has to keep them.
TARGETS = (
    [f"tabula_data_new/shendure/{f}/training_data.scmpra" for f in [
        "shendure_cm_moib_nb_phantom", "shendure_cm_nb_phantom", "shendure_cm_zinb_phantom",
        "shendure_obs_nb", "shendure_obs_zinb"]]
    + [f"tabula_data_new/seelig/{f}/training_data.scmpra" for f in [
        "seelig_cm_moib_nb_phantom", "seelig_cm_moib_zinb_phantom",
        "seelig_cm_nb_phantom", "seelig_cm_zinb_phantom"]]
    + [f"tabula_data/cohen/{f}/training_data.scmpra" for f in [
        "cohen_cm_zinb_phantom_20260401", "cohen_obs_zinb_phantom_20260401"]]
    + ["tabula_data/cohen/retina_single_counting_u6.scmpra"]
)


def canonical_order(names):
    from scMPRAforge.core import MPRA_UMIWISE_COLUMN_ORDER, MPRA_DERIVED_COLUMNS
    order = [c for c in MPRA_UMIWISE_COLUMN_ORDER if c in names]
    order += sorted(set(names) & MPRA_DERIVED_COLUMNS)
    assert set(order) == set(names), f"Unexpected columns: {sorted(set(names) - set(order))}"
    return order


def rewrite_part(path):
    """Rewrite one part file; return (rows, sum of MPRA UMIs, columns, rewritten?).

    Streams one row group at a time: parts range from a dozen rows to over 1e8.
    """
    from scMPRAforge.core import MPRA_COUNT_COLUMNS, _mpra_column_mapping
    path = Path(path)
    old_file = pq.ParquetFile(path)
    names = old_file.schema_arrow.names
    mapping = _mpra_column_mapping(names)
    order = canonical_order([mapping[c] for c in names])
    counts = sorted(set(order) & MPRA_COUNT_COLUMNS)
    rows, n_groups = old_file.metadata.num_rows, old_file.num_row_groups
    if names == order and all(pa.types.is_integer(old_file.schema_arrow.field(c).type) for c in counts):
        total = sum(pc.sum(old_file.read_row_group(i, columns=["mpra_umis"])["mpra_umis"]).as_py() or 0
                    for i in range(n_groups))
        return rows, int(total), order, False

    def convert(old):
        new = old.rename_columns([mapping[c] for c in old.column_names]).select(order)
        for c in counts:
            ints = pc.cast(new[c], pa.int64(), safe=True)
            assert pc.all(pc.fill_null(pc.greater_equal(ints, 0), True)).as_py(), f"Negative {c}: {path}"
            if c == "mpra_umis":
                assert ints.null_count == 0, f"{ints.null_count} missing MPRA UMI counts: {path}"
            new = new.set_column(new.schema.get_field_index(c), c, ints)
        for signal in ["mpra", "transfection"]:
            reads, umis = f"{signal}_reads", f"{signal}_umis"
            if reads in order and umis in order:
                ok = pc.all(pc.fill_null(pc.greater_equal(new[reads], new[umis]), True)).as_py()
                assert ok, f"{reads} < {umis}: {path}"
        return new

    # Target schema, with pandas metadata describing the canonical names and types.
    head = convert(old_file.read_row_group(0)).slice(0, 1000)
    schema = pa.Table.from_pandas(head.to_pandas(
        types_mapper=lambda typ: pd.Int64Dtype() if pa.types.is_integer(typ) else None),
        preserve_index=False).schema
    assert schema.names == order, f"Schema order {schema.names} != {order}: {path}"
    assert not any(pa.types.is_null(t) for t in schema.types), f"Untyped column in {schema}: {path}"

    tmp = path.with_name(path.name + ".tmp")
    total = 0
    with pq.ParquetWriter(tmp, schema, compression="gzip") as writer:
        for i in range(n_groups):
            new = convert(old_file.read_row_group(i)).cast(schema)
            total += pc.sum(new["mpra_umis"]).as_py() or 0
            writer.write_table(new, row_group_size=max(new.num_rows, 1))
    new_file = pq.ParquetFile(tmp)
    assert (new_file.metadata.num_rows, new_file.num_row_groups) == (rows, n_groups), (
        f"(rows, row groups) changed: {(rows, n_groups)} -> "
        f"{(new_file.metadata.num_rows, new_file.num_row_groups)}: {path}")
    for i in range(n_groups):
        old, new = old_file.read_row_group(i), new_file.read_row_group(i)
        assert new.num_rows == old.num_rows, f"Row group {i}: {old.num_rows} -> {new.num_rows} rows: {path}"
        for c in names:
            target = new[mapping[c]]
            assert old[c].cast(target.type).equals(target), f"Values changed in {c}, row group {i}: {path}"
    shutil.copymode(path, tmp)
    os.replace(tmp, path)
    return rows, int(total), order, True


def migrate(obj, pool):
    from scMPRAforge.core import scMPRA_data, MPRA_SCHEMA_VERSION
    import dask
    parts = sorted((obj / "data.parquet").glob("*.parquet"))
    assert parts, f"No parquet parts: {obj}"
    for stale in (obj / "data.parquet").glob("*.parquet.tmp"):
        print(f"removing interrupted temp file {stale}", flush=True)
        stale.unlink()
    before = sorted(p.name for p in (obj / "data.parquet").iterdir())
    results = list(pool.map(rewrite_part, map(str, parts)))
    rows = sum(r[0] for r in results)
    total = sum(r[1] for r in results)
    schemas = {tuple(r[2]) for r in results}
    assert len(schemas) == 1, f"Partition schemas disagree: {obj}: {schemas}"
    schema = list(schemas.pop())
    assert rows > 0, f"No rows: {obj}"
    after = sorted(p.name for p in (obj / "data.parquet").iterdir())
    assert before == after, f"Part files changed: {obj}: {set(before) ^ set(after)}"

    meta_path = obj / "members.json"
    meta = json.loads(meta_path.read_text())
    tmp = meta_path.with_name("members.json.tmp")
    tmp.write_text(json.dumps({**meta, "schema_version": MPRA_SCHEMA_VERSION}))
    shutil.copymode(meta_path, tmp)
    os.replace(tmp, meta_path)

    loaded = scMPRA_data.from_parquet(obj)
    assert loaded.schema_version == MPRA_SCHEMA_VERSION, f"Loaded version {loaded.schema_version}: {obj}"
    assert list(loaded.data.columns) == schema, f"Loaded columns {list(loaded.data.columns)} != {schema}: {obj}"
    # Dask maps one partition per part file, so a partition can exceed 1e8 rows;
    # two at a time bounds the memory of this reload.
    n_loaded, sum_loaded = dask.compute(
        loaded.data.map_partitions(len).sum(), loaded.data["mpra_umis"].sum(),
        scheduler="threads", num_workers=2)
    assert (int(n_loaded), int(sum_loaded)) == (rows, total), (
        f"Loaded (rows, MPRA UMIs) {(int(n_loaded), int(sum_loaded))} != {(rows, total)}: {obj}")
    return dict(object=str(obj.relative_to(SHARED)), parts=len(parts),
                parts_rewritten=sum(r[3] for r in results), rows=rows, mpra_umis=total, columns=schema)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    from scMPRAforge.core import _mpra_column_mapping, MPRA_SCHEMA_VERSION

    objects = [SHARED / t for t in TARGETS]
    assert len({o.resolve() for o in objects}) == 12, f"Expected 12 distinct targets, got {len(set(objects))}"
    for obj in objects:
        assert obj.is_dir() and obj == obj.resolve(), f"Not a real directory: {obj}"
        meta = json.loads((obj / "members.json").read_text())
        assert meta["table_type"] == "mpra_umiwise", f"{obj}: table_type {meta['table_type']}"
        version = meta.get("schema_version", 1)
        assert version in (1, MPRA_SCHEMA_VERSION), f"{obj}: schema_version {version}"
        names = pq.ParquetDataset(obj / "data.parquet").schema.names
        mapping = _mpra_column_mapping(names)
        renamed = {old: new for old, new in mapping.items() if old != new}
        canonical_order(list(mapping.values()))
        print(f"v{version} {obj.relative_to(SHARED)}\n    rename {renamed}", flush=True)
    if args.dry_run:
        raise SystemExit(0)

    report = []
    with ProcessPoolExecutor(N_WORKERS, mp_context=multiprocessing.get_context("spawn")) as pool:
        for obj in objects:
            record = migrate(obj, pool)
            report.append(record)
            print("VERIFIED", json.dumps(record), flush=True)
    (HERE / "migration_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"ALL {len(report)} OBJECTS VERIFIED", flush=True)
