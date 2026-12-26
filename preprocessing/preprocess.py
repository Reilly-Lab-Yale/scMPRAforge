"""
Raw reads -> molecules -> scMPRA tables, for the three datasets.

    python preprocess.py reference               # authors' files -> barcode lists, barcode-CRE maps, called cells
    python preprocess.py parse DATASET LIBRARY   # reads -> molecules, with barcodes matched to their lists
    python preprocess.py table DATASET           # molecules -> UMI-wise scMPRA table (and Zhao's reporter table)
    python preprocess.py validate DATASET        # load the table with scMPRAforge, validate it, write .scmpra
"""
import argparse
import gzip
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

import molecules as mol
from call_reporters import call_reporters
from datasets import EXCLUDED_FLOWCELL, FASTQ_NUMBER, LAYOUTS, LIBRARIES

COLUMNS = ["cell_bc", "rep_id", "cre_id", "cell_type", "mpra_bc", "mpra_umis", "mpra_reads",
           "transfection_bc", "transfection_umis", "transfection_reads", "dna_reads"]
HERE = Path(__file__).parent
WORK = Path(os.environ.get("SCMPRA_WORK", "."))


def barcode_list(dataset, name):
    """
    Allowed barcodes, as a table with columns barcode and read_as. A barcode is replaced by read_as, which differs
    from it in two cases: 10x beads carry a different cell barcode on the feature-capture oligo than on the poly-dT
    oligo, and each round-1 well of the split-pool kit has two primers. Both are read as the poly-dT barcode.
    """
    if name in ("tenx_dt", "tenx_capture"):
        t = pd.read_csv(WORK / "reference" / "10x_3M-february-2018.tsv.gz", sep="\t")
        t = pd.DataFrame({"barcode": t[name.removeprefix("tenx_")], "read_as": t.dt})
    elif name in ("round1", "round23"):
        t = pd.read_csv(HERE / "barcodes" / f"splitseq_{dict(round1='round1', round23='round2_round3')[name]}.tsv", sep="\t")
        t["read_as"] = t.groupby("well").barcode.transform("first")
    else:
        t = pd.read_csv(WORK / "reference" / dataset / f"{name}.tsv", sep="\t")
        t["read_as"] = t.barcode
    assert t.barcode.is_unique, f"{dataset} {name}: duplicate barcodes"
    return t


def write_references(sources, whitelist):
    """
    Per dataset: barcode lists with cre_id where the barcode determines the CRE, and cells.tsv with the called cells
    (library_cell = poly-dT cell barcode, cell_bc = name unique within the dataset).
    """
    sources, out = Path(sources), WORK / "reference"
    for d in LIBRARIES:
        (out / d).mkdir(parents=True, exist_ok=True)

    def write(table, dataset, name, n):
        assert len(table) == n and not table.isna().any().any(), f"{dataset} {name}: {len(table)} rows, expected {n}"
        table.to_csv(out / dataset / f"{name}.tsv", sep="\t", index=False)

    pd.read_csv(whitelist, sep="\t", names=["capture", "dt"]).to_csv(out / "10x_3M-february-2018.tsv.gz", sep="\t", index=False)

    # Lalanne: each reporter barcode (oBC) pairs with one mRNA barcode (mBC) and one CRE
    t = pd.read_csv(sources / "lalanne/geo/GSE217686_assigned_oBC_CRE_mBC_joined_counts_sc_rep_mEB_series.txt.gz", sep="\t")
    t = t[["oBC", "mBC", "CRE_id"]].drop_duplicates().rename(columns={"CRE_id": "cre_id"})
    assert t.oBC.is_unique and t.mBC.is_unique, "Lalanne barcodes do not pair one to one"
    write(t.rename(columns={"oBC": "barcode", "mBC": "mbc"}), "lalanne", "obc", 28938)
    write(t.rename(columns={"mBC": "barcode", "oBC": "obc"}), "lalanne", "mbc", 28938)
    c = pd.read_csv(sources / "ours/lalanne_meb_cbc_to_cell_type_mapping.txt", sep="\t")
    lane, barcode = c.index.str.extract(r"^(\w+)_([ACGT]{16})-1$").T.to_numpy()
    replicate = {lib.removesuffix("_mrna"): rep for lib, (rep, *_) in LIBRARIES["lalanne"].items()}
    write(pd.DataFrame({"lane": lane, "rep_id": pd.Series(lane).map(replicate), "library_cell": barcode,
                        "cell_bc": lane + "_" + barcode, "cell_type": c.annotation.to_numpy()}), "lalanne", "cells", 43799)

    # Zhao: the authors release one row per molecule, each with the CRE barcode, its CRE name and the cell's cluster
    cres, cells = [], []
    for rep in ("rep1", "rep2"):
        t = pd.read_csv(sources / f"zhao/zenodo/scMPRA.zip.d/scMPRA/data/sc_expression_retina/retina_pBC_ec_rBC_ec_{rep}.csv")
        cres.append(t[["pBC", "name"]])
        cells.append(t[["cellBC", "cluster"]].assign(lane=rep, rep_id=rep))
    cres = pd.concat(cres).drop_duplicates().rename(columns={"pBC": "barcode", "name": "cre_id"})
    assert cres.cre_id.is_unique, "Zhao: a CRE has more than one barcode"
    write(cres, "zhao", "cre", 115)
    cells = pd.concat(cells).drop_duplicates().rename(columns={"cellBC": "library_cell", "cluster": "cell_type"})
    cells["cell_bc"] = cells.rep_id + "_" + cells.library_cell
    write(cells[["lane", "rep_id", "library_cell", "cell_bc", "cell_type"]], "zhao", "cells", 22151)

    # Yin: five barcodes were synthesized for each CRE
    t = pd.read_csv(sources / "yin/geo/GSE269036_R1-MPRA_processed_data.csv.gz")
    t = pd.DataFrame({"barcode": t.barcodes.str.findall("[ACGT]{10}"), "cre_id": t.enhancer_sequence})
    assert (t.barcode.str.len() == 5).all(), "Yin: a CRE does not have five barcodes"
    write(t.explode("barcode"), "yin", "mpra", 6730)
    c = pd.read_csv(sources / "ours/yin_acceptible_cells_and_cell_type.tsv", sep="\t")
    r1, r23 = (barcode_list("yin", n) for n in ("round1", "round23"))
    r1, r23 = (t.drop_duplicates("well").set_index("well").barcode for t in (r1, r23))
    wells = c.barcode.str.split("_", expand=True)
    write(pd.DataFrame({"lane": "rep1", "rep_id": "rep1", "library_cell": wells[0].map(r1) + wells[1].map(r23) + wells[2].map(r23),
                        "cell_bc": c.barcode, "cell_type": c.cell_type}), "yin", "cells", len(c))


def match_segments(codes, segments, lists):
    """Correct each listed segment of a joined barcode; returns (corrected codes, all segments matched)."""
    keep, out = np.ones(len(codes), bool), np.zeros(len(codes), np.uint64)
    end = sum(length for *_, length, _ in segments)
    for *_, length, name in segments:
        end -= length
        part = (codes >> np.uint64(2 * end)) & np.uint64(4 ** length - 1)
        if name is not None:
            t = lists[name]
            allowed = mol.encode_strings(t.barcode)
            at = mol.match_to_list(part, allowed, length)
            keep &= at >= 0
            part = mol.encode_strings(t.read_as)[at]
        out |= part << np.uint64(2 * end)
    return out, keep


def pool(tables):
    return mol.tally(*(np.concatenate([t[k] for t in tables]) for k in (*mol.KEYS, "reads")))


def parse_library(dataset, library, cores, max_reads=None):
    _, layout_name, runs = LIBRARIES[dataset][library]
    layout = LAYOUTS[layout_name]
    plain = {k: [s[:3] for s in layout[k]] for k in mol.KEYS} | {"anchors": layout["anchors"]}
    mates = sorted({s[0] for s in sum(plain.values(), [])})
    tables, qc = [], []
    for run in runs:
        paths = {m: next((WORK / "raw" / dataset).glob(f"{run}_{FASTQ_NUMBER[dataset][m]}.fastq*")) for m in mates}
        table, counts = mol.parse(paths, plain, cores, max_reads=max_reads, exclude=EXCLUDED_FLOWCELL.get(run))
        tables.append(table)
        qc.append({"run": run, **counts})
    m = pool(tables)
    lists = {s[3]: barcode_list(dataset, s[3]) for k in ("cell", "bc") for s in layout[k] if s[3]}
    good = {}
    for key in ("cell", "bc"):
        if layout[key]:
            m[key], good[key] = match_segments(m[key], layout[key], lists)
    keep = np.logical_and.reduce(list(good.values()))
    summary = {"dataset": dataset, "library": library, "runs": qc,
               **{f"reads_{k}_in_list": int(m["reads"][g].sum()) for k, g in good.items()},
               "reads_kept": int(m["reads"][keep].sum())}
    m = mol.tally(*(m[k][keep] for k in (*mol.KEYS, "reads")))
    summary["molecules"] = len(m["reads"])
    out = WORK / "molecules" / dataset
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(m).to_parquet(out / f"{library}.parquet")
    (out / f"{library}.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


def load_clean(dataset, library, cells):
    """Clean molecules of one library as a table with strings for barcodes, and its QC counts."""
    layout = LAYOUTS[LIBRARIES[dataset][library][1]]
    width = {k: sum(s[2] for s in layout[k]) for k in mol.KEYS}
    m = pd.read_parquet(WORK / "molecules" / dataset / f"{library}.parquet")
    m, qc = mol.clean({k: v.to_numpy() for k, v in m.items()}, mol.encode_strings(cells.library_cell), width["umi"])
    name = dict(zip(mol.encode_strings(cells.library_cell), cells.cell_bc))
    codes, inverse = np.unique(m["bc"], return_inverse=True)
    return pd.DataFrame({"cell_bc": pd.Series(m["cell"]).map(name), "bc": mol.decode(codes, width["bc"])[inverse],
                         "reads": m["reads"]}), qc


def per_barcode(m, prefix):
    """Molecules -> UMIs and reads per (cell, barcode)."""
    return m.groupby(["cell_bc", "bc"]).reads.agg(["size", "sum"]).set_axis([f"{prefix}_umis", f"{prefix}_reads"], axis=1)


def build_table(dataset, cores=1):
    ref = WORK / "reference" / dataset
    cells = pd.read_csv(ref / "cells.tsv", sep="\t")
    mrna, reporter, qc = [], [], {}
    for library in LIBRARIES[dataset]:
        if library == "dna":
            continue
        lane, kind = library.rsplit("_", 1)
        m, qc[library] = load_clean(dataset, library, cells[cells.lane == lane])
        if kind == "mrna":
            mrna.append(per_barcode(m, "mpra"))
        else:
            pairs = per_barcode(m, "transfection")
            reporter.append(pairs[call_reporters(pairs.transfection_umis, cells.cell_bc[cells.lane == lane], cores)])
            qc[library]["pairs"] = {"any UMIs": len(pairs), "called": len(reporter[-1]),
                                    "fewest UMIs of a called pair": int(reporter[-1].transfection_umis.min())}
    t = pd.concat(mrna).reset_index().rename(columns={"bc": "mpra_bc"})
    summary = {"dataset": dataset, "libraries": qc}
    if reporter:
        r = pd.concat(reporter).reset_index()
        summary["reporter detections"] = len(r)

    if dataset == "lalanne":
        # The reporter names one mRNA barcode, so a detection without mRNA is a measured zero, and mRNA without a
        # detection is not evidence of transfection.
        pairs = pd.read_csv(ref / "obc.tsv", sep="\t").rename(columns={"barcode": "transfection_bc", "mbc": "mpra_bc"})
        r = r.rename(columns={"bc": "transfection_bc"}).merge(pairs, on="transfection_bc", validate="many_to_one")
        n, n_mrna = len(r), len(t)
        t = r.merge(t, on=["cell_bc", "mpra_bc"], how="left", validate="one_to_one")
        assert len(t) == n, f"joining mRNA changed the number of detections: {n} -> {len(t)}"
        summary["mRNA (cell, barcode) pairs"] = n_mrna
        summary["mRNA pairs without a reporter, dropped"] = n_mrna - int(t.mpra_umis.notna().sum())
        t = t.fillna({"mpra_umis": 0, "mpra_reads": 0})
    elif dataset == "zhao":
        cre = pd.read_csv(ref / "cre.tsv", sep="\t").set_index("barcode").cre_id
        t["cre_id"] = t.mpra_bc.str[:8].map(cre)
        r["cre_id"] = r.bc.map(cre)
        r = r.merge(cells[["cell_bc", "rep_id"]], on="cell_bc", validate="many_to_one")
        coarse = r[["rep_id", "cell_bc", "cre_id"]].sort_values(["rep_id", "cell_bc", "cre_id"])
        assert not coarse.duplicated().any() and not coarse.isna().any().any(), "Zhao reporter table is malformed"
        coarse.to_csv(WORK / "tables" / "zhao_reporter.tsv.gz", sep="\t", index=False)
        found = pd.MultiIndex.from_frame(t[["cell_bc", "cre_id"]]).isin(pd.MultiIndex.from_frame(coarse[["cell_bc", "cre_id"]]))
        summary["rows with the reporter of their CRE"] = int(found.sum())
    else:
        t["cre_id"] = t.mpra_bc.map(pd.read_csv(ref / "mpra.tsv", sep="\t").set_index("barcode").cre_id)
        dna = pd.read_parquet(WORK / "molecules" / dataset / "dna.parquet").groupby("bc").reads.sum()
        dna.index = mol.decode(dna.index.to_numpy(), 10)
        t["dna_reads"] = t.mpra_bc.map(dna).fillna(0)

    n = len(t)
    t = t.merge(cells[["cell_bc", "rep_id", "cell_type"]], on="cell_bc", validate="many_to_one")
    assert len(t) == n, f"joining cells changed the number of rows: {n} -> {len(t)}"
    t = t[[c for c in COLUMNS if c in t]].sort_values(["rep_id", "cell_bc", "mpra_bc"], ignore_index=True)
    counts = [c for c in t if c.endswith(("_umis", "_reads"))]
    t = t.astype(dict.fromkeys(counts, "int64"))
    assert not t.isna().any().any(), f"missing values: {t.isna().sum().to_dict()}"
    assert not t.duplicated(["cell_bc", "mpra_bc"]).any(), "a (cell, barcode) has two rows"
    assert (t.groupby("mpra_bc").cre_id.nunique() == 1).all(), "a barcode has two CREs"
    assert (t.mpra_reads >= t.mpra_umis).all() and ((t.mpra_umis == 0) == (t.mpra_reads == 0)).all(), "fewer reads than UMIs"
    summary["table"] = {
        "rows": n, "rows with mpra_umis = 0": int((t.mpra_umis == 0).sum()), "mpra_umis": int(t.mpra_umis.sum()),
        "called cells": len(cells), "cells in table": t.cell_bc.nunique(), "cres": t.cre_id.nunique(),
        "barcodes": t.mpra_bc.nunique(), "median barcodes per cell in table": float(t.groupby("cell_bc").size().median()),
        "rows per replicate": t.rep_id.value_counts().to_dict(), "rows per cell type": t.cell_type.value_counts().to_dict()}
    path = WORK / "tables" / f"{dataset}.tsv.gz"
    with gzip.open(path, "wt") as f:
        f.write("##scmpra-version=2\n")
        t.to_csv(f, sep="\t", index=False)
    (WORK / "tables" / f"{dataset}_qc.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


def validate_table(dataset):
    from scMPRAforge.core import scMPRA_data
    data = scMPRA_data.from_tsv(str(WORK / "tables" / f"{dataset}.tsv.gz"))
    if dataset == "zhao":
        data.set_coarse_reporter(pd.read_csv(WORK / "tables" / "zhao_reporter.tsv.gz", sep="\t"))
    data.validate()
    data.to_parquet(str(WORK / "tables" / f"{dataset}.scmpra"))
    print(f"{dataset}: valid {data.table_type} table, {len(data.data)} rows")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="step", required=True)
    a = sub.add_parser("parse")
    a.add_argument("dataset", choices=LIBRARIES)
    a.add_argument("library")
    a.add_argument("--cores", type=int, default=1)
    a.add_argument("--max-reads", type=int)
    a = sub.add_parser("reference")
    a.add_argument("--sources", required=True, help="directory of the authors' released files")
    a.add_argument("--whitelist", required=True, help="10x 3M-february-2018 translation table")
    for step in ("table", "validate"):
        a = sub.add_parser(step)
        a.add_argument("dataset", choices=LIBRARIES)
        a.add_argument("--cores", type=int, default=1)
    args = p.parse_args()
    if args.step == "reference":
        write_references(args.sources, args.whitelist)
    elif args.step == "table":
        (WORK / "tables").mkdir(exist_ok=True)
        build_table(args.dataset, args.cores)
    elif args.step == "validate":
        validate_table(args.dataset)
    else:
        parse_library(args.dataset, args.library, args.cores, args.max_reads)
