"""build_table on a few hand-made molecules per dataset, then the package's own validation."""
import pandas as pd
import pytest

import molecules as mol
import preprocess
from call_reporters import call_reporters

C1, C2 = "A" * 16, "C" * 16


@pytest.fixture
def work(tmp_path, monkeypatch):
    monkeypatch.setattr(preprocess, "WORK", tmp_path)
    # the mixture needs more than two cells; it has its own test
    monkeypatch.setattr(preprocess, "call_reporters", lambda counts, *_: (counts >= 3).to_numpy())
    (tmp_path / "tables").mkdir()

    def write(dataset, references, libraries):
        for d in ("reference", "molecules"):
            (tmp_path / d / dataset).mkdir(parents=True)
        for name, t in references.items():
            pd.DataFrame(t).to_csv(tmp_path / "reference" / dataset / f"{name}.tsv", sep="\t", index=False)
        for name, rows in libraries.items():
            cell, bc, umi, reads = zip(*rows)
            pd.DataFrame({"cell": mol.encode_strings(cell) if cell[0] else 0, "bc": mol.encode_strings(bc),
                          "umi": mol.encode_strings(umi), "reads": reads}
                         ).to_parquet(tmp_path / "molecules" / dataset / f"{name}.parquet")
        monkeypatch.setitem(preprocess.LIBRARIES, dataset,
                            {k: v for k, v in preprocess.LIBRARIES[dataset].items() if k in libraries})
        preprocess.build_table(dataset)
        preprocess.validate_table(dataset)
        return pd.read_csv(tmp_path / "tables" / f"{dataset}.tsv.gz", sep="\t", comment="#")
    return write


def cells(lane, prefix, names=(C1, C2)):
    return {"lane": lane, "rep_id": "r", "library_cell": list(names), "cell_bc": [f"{prefix}{c}" for c in ("1", "2")],
            "cell_type": ["T", "U"]}


def umis(cell, bc, n, reads=20, length=12):
    # far enough apart not to be merged, and different for each barcode, as in one cell a UMI names one transcript
    codes = [mol.decode([5000 * (i + 1) + 333 * "ACGT".index(bc[0])], length)[0] for i in range(n)]
    return [(cell, bc, u, reads) for u in codes]


def test_lalanne_rows_are_reporter_detections(work):
    o1, o2, m1, m2 = "G" * 16, "T" * 16, "G" * 15, "T" * 15
    t = work("lalanne", {"cells": cells("A1", "x"), "obc": {"barcode": [o1, o2], "mbc": [m1, m2], "cre_id": ["e1", "e2"]}}, {
        "A1_reporter": umis(C1, o1, 3) + umis(C2, o2, 4) + umis(C2, o1, 2),
        "A1_mrna": umis(C1, m1, 2) + umis(C1, m2, 1)})
    assert t[["cell_bc", "cre_id", "mpra_umis", "mpra_reads", "transfection_umis"]].values.tolist() == [
        ["x1", "e1", 2, 40, 3], ["x2", "e2", 0, 0, 4]]


def test_zhao_keeps_mrna_without_reporter(work, tmp_path):
    p1, p2, r1 = "ACGTACGT", "TTGGCCAA", "G" * 24
    t = work("zhao", {"cells": cells("rep1", "x"), "cre": {"barcode": [p1, p2], "cre_id": ["e1", "e2"]}}, {
        "rep1_reporter": umis(C1, p1, 3) + umis(C2, p2, 1), "rep1_mrna": umis(C2, p1 + r1, 2)})
    assert t[["cell_bc", "cre_id", "mpra_bc", "mpra_umis"]].values.tolist() == [["x2", "e1", p1 + r1, 2]]
    assert pd.read_csv(tmp_path / "tables/zhao_reporter.tsv.gz", sep="\t").values.tolist() == [["r", "x1", "e1"]]


def test_yin_dna_reads(work):
    b1, b2 = "ACGTACGTAC", "TTGGCCAATT"
    names = ("A" * 24, "C" * 24)
    t = work("yin", {"cells": cells("rep1", "x", names), "mpra": {"barcode": [b1, b2], "cre_id": ["e1", "e1"]}}, {
        "rep1_mrna": umis(names[0], b1, 2, length=10) + umis(names[1], b2, 1, length=10),
        "dna": [("", b1, "A" * 10, 3), ("", b1, "C" * 10, 4)]})
    assert t[["cell_bc", "mpra_bc", "mpra_umis", "dna_reads"]].values.tolist() == [["x1", b1, 2, 7], ["x2", b2, 1, 0]]


def test_reporter_calls():
    # g1: 40 cells of background at 1 UMI and 5 real ones; g2: background only
    n = {("g1", f"c{i}"): 1 for i in range(40)} | {("g1", f"d{i}"): 50 + i for i in range(5)} | {("g2", f"c{i}"): 1 for i in range(9)}
    index = pd.MultiIndex.from_tuples([(c, b) for b, c in n], names=["cell_bc", "bc"])
    counts = pd.Series(list(n.values()), index=index).sample(frac=1, random_state=0)
    cells = [f"c{i}" for i in range(495)] + [f"d{i}" for i in range(5)]
    called = counts[call_reporters(counts, cells, 2)]
    assert sorted(called.index) == [(f"d{i}", "g1") for i in range(5)]
