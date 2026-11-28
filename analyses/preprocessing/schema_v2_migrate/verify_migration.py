"""Check the migrated primary .scmpra objects against independent references.

1. Only data parts and members.json changed inside the objects; nothing changed beside them.
2. Each ortho training table equals the one in the published HuggingFace archive of that fit.
3. Orthos still load and yield Bounds, both flat (embedded training table) and
   pointer-mode (training data read from a path outside the ortho). The
   pointer-mode orthos guard the sources left under legacy names.
"""
import hashlib
import io
import subprocess
import tarfile
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from migrate_primary import SHARED, TARGETS

BACKUP = Path("/nfs/roberts/scratch/pi_skr2/mcn26/schema_v2_backup_2026-11-28")
RELEASE = Path("/nfs/roberts/project/pi_skr2/mcn26/hf_scmpra_signal_first/release/orthos")
# (directory, ortho name): one flat ortho per dataset, then one pointer-mode ortho per source
LOAD_TESTS = [
    ("tabula_data_new/shendure", "shendure_obs_nb"),
    ("tabula_data_new/seelig", "seelig_cm_nb_phantom"),
    ("tabula_data/cohen", "cohen_obs_zinb_phantom_20260401"),
    ("tabula_data_new/takeshi", "takeshi_obs_nb"),
    ("tabula_data/cohen", "cohen_obs_nb_phantom_20260401"),
]


def read_parts(parts):
    """Concatenate (name, bytes-or-path) parquet parts in name order."""
    return pa.concat_tables([pq.read_table(src) for _, src in sorted(parts, key=lambda p: p[0])])


def check_changed_files():
    pre = dict(reversed(line.rstrip("\n").split("  ", 1)) for line in (BACKUP / "pre_sha256.txt").open())
    assert len(pre) == 283, f"Expected 283 backed-up files, got {len(pre)}"
    for rel, old in pre.items():
        new = hashlib.sha256((SHARED / rel).read_bytes()).hexdigest()
        # backed-up objects that are not migration targets must be byte-identical
        migrated = any(rel.startswith(t + "/") for t in TARGETS)
        mutable = migrated and (rel.endswith("members.json") or "/data.parquet/" in rel)
        assert mutable or new == old, f"File outside the rewrite changed: {rel}"
        assert not mutable or new != old, f"File was not rewritten: {rel}"
    now = sorted(f for t in TARGETS for f in map(str, (SHARED / t).rglob("*")) if Path(f).is_file())
    expected = sorted(str(SHARED / r) for r in pre if any(r.startswith(t + "/") for t in TARGETS))
    assert now == expected, f"Files added to or removed from the objects: {set(now) ^ set(expected)}"
    listing = subprocess.run(
        ["bash", "-c", f"grep training_data.scmpra {BACKUP}/targets.txt | while read t; do "
         "find \"$(dirname \"$t\")\" -path \"$t\" -prune -o -type f -printf '%p\\t%s\\t%T@\\n'; done | sort"],
        cwd=SHARED, check=True, capture_output=True, text=True, env={"LC_ALL": "C", "PATH": "/usr/bin:/bin"}).stdout
    before = sorted((BACKUP / "siblings_before.tsv").read_text().splitlines())
    after = sorted(listing.splitlines())
    assert before == after, (
        f"Sibling ortho files changed path, size or mtime: {len(set(before) ^ set(after))} entries differ")
    print(f"CHANGED-FILE CHECK OK: {len(pre)} object files, {len(before)} sibling files untouched", flush=True)


def check_against_release():
    tables = [t for t in TARGETS if t.endswith("training_data.scmpra")]
    assert len(tables) == 11, f"Expected 11 ortho training tables, got {len(tables)}"
    for t in tables:
        fit = Path(t).parent.name
        local = read_parts([(p.name, p) for p in (SHARED / t / "data.parquet").glob("*.parquet")])
        with tarfile.open(RELEASE / f"{fit}.tar.gz") as tar:
            members = [m for m in tar if "/training_data.scmpra/data.parquet/" in m.name and m.isfile()]
            published = read_parts([(Path(m.name).name, io.BytesIO(tar.extractfile(m).read())) for m in members])
        assert local.column_names == published.column_names, (
            f"{fit}: columns {local.column_names} != published {published.column_names}")
        assert local.num_rows == published.num_rows, f"{fit}: {local.num_rows} rows != published {published.num_rows}"
        if not local.equals(published):
            keys = [(c, "ascending") for c in local.column_names]
            assert local.sort_by(keys).equals(published.sort_by(keys)), f"{fit}: values differ from the published table"
            print(f"  {fit}: equal after sorting rows", flush=True)
        print(f"MATCHES PUBLISHED {fit}: {local.num_rows} rows, {len(local.column_names)} columns", flush=True)


def check_loads():
    import os
    from distributed import Client, LocalCluster
    from scMPRAforge.core import ortho, Bounds
    threads = int(os.environ.get("SLURM_CPUS_PER_TASK", 1))
    with LocalCluster(n_workers=1, threads_per_worker=threads, processes=False,
                      dashboard_address=None) as cluster, Client(cluster) as client:
        for directory, name in LOAD_TESTS:
            obj = ortho.load(client, SHARED / directory, name)
            assert obj.training_data.schema_version == 2, f"{name}: schema_version {obj.training_data.schema_version}"
            assert "mpra_umis" in obj.training_data.data.columns, f"{name}: {list(obj.training_data.data.columns)}"
            assert Bounds.from_ortho(obj) is not None, f"{name}: no Bounds"
            print(f"LOADED ORTHO AND BOUNDS {name}", flush=True)
            del obj


if __name__ == "__main__":
    check_changed_files()
    check_against_release()
    check_loads()
    print("MIGRATION VERIFIED", flush=True)
