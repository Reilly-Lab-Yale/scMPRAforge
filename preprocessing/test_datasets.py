import numpy as np
import pandas as pd
import pytest

import molecules as mol
from datasets import LAYOUTS, LIBRARIES
from preprocess import match_segments

# One read pair per layout, taken from the runs in LIBRARIES (bases called N filled in from the constant sequence).
READS = {
    "lalanne_mrna": ("CCGGTGATCCTAGCTCTGTTGGTGAAAC", "AGGCAGAGGCTCCCCTCGACAAGCTCACCTAAGAGCGGC",
                     "CCGGTGATCCTAGCTC", "AGGCAGAGGCTCCCC", "TGTTGGTGAAAC"),
    "lalanne_reporter": ("CACTGGGAGATATGGCGTACATTAATGC", "GGCGACTAATATAGCGGCTT",
                         "CACTGGGAGATATGGC", "GGCGACTAATATAGCG", "GTACATTAATGC"),
    "zhao_mrna": ("AGTGATCAGAGAGGGCATCAGTTTTTTC",
                  "GAGCTGTACAAGTAACTGCGATCAGCCGATAAGGAACCCGCGCTATACCGGTATCGCATTTTCTATCACACGCGAAAACCTGGCCGCTAAGATACATTGA",
                  "AGTGATCAGAGAGGGC", "CAGCCGATATTTTCTATCACACGCGAAAACCT", "ATCAGTTTTTTC"),
    "zhao_reporter": ("GACACGCAGCCGAAATTCATATAATGCT", "CCGGTAAGCTCCCGGGAGCTTGTACGAGTCCGCTTTAAGGCCGG",
                      "GACACGCAGCCGAAAT", "ACGAGTCC", "TCATATAATGCT"),
    "yin_mrna": ("GCAAGATCGCCGTGTAATAATTCTAGAAATCGGTAACCAGCTATACAGGAGCGGGG",
                 "ACGCTGGGGTCGACTGGAGTGGCCGATGTTTCGCATCGGCGTACGACTCGCATACAATCCACGTGCTTGAGACTGTGGCATTCCTATTTTTTTT",
                 "CATTCCTACGCATACACGACTGGA", "AATCGGTAAC", "ACGCTGGGGT"),
    "yin_dna": ("AACTCAATCGCAGCTATACAGGAGCGGGG", "TCCACTTCCA", "", "AACTCAATCG", "TCCACTTCCA"),
}


@pytest.mark.parametrize("name", LAYOUTS)
def test_layout_reads_the_right_bases(name, tmp_path):
    r1, r2, cell, bc, umi = READS[name]
    paths = {}
    for mate, seq in ((1, r1), (2, r2)):
        paths[mate] = tmp_path / f"{mate}.fastq"
        paths[mate].write_text(f"@r\n{seq}\n+\n{'I' * len(seq)}\n")
    plain = {k: [s[:3] for s in LAYOUTS[name][k]] for k in mol.KEYS} | {"anchors": LAYOUTS[name]["anchors"]}
    m, qc = mol.parse(paths, plain)
    assert qc == {"reads": 1, "reads_not_excluded": 1, "reads_anchored": 1, "reads_good_quality": 1}
    assert mol.decode(m["bc"], len(bc)).tolist() == [bc]
    assert mol.decode(m["umi"], len(umi)).tolist() == [umi]
    if cell:
        assert mol.decode(m["cell"], len(cell)).tolist() == [cell]


def test_libraries_name_known_layouts_and_unique_runs():
    libraries = [lib for d in LIBRARIES.values() for lib in d.values()]
    runs = [r for _, _, rs in libraries for r in rs]
    assert {layout for _, layout, _ in libraries} == set(LAYOUTS)
    assert len(runs) == len(set(runs)) == 22


def test_match_segments():
    lists = {"a": pd.DataFrame({"barcode": ["AAAA", "CCCC", "TTTT"], "read_as": ["AAAA", "CCCC", "AAAA"]})}
    segments = [(1, 0, 4, "a"), (1, 4, 3, None)]
    codes = mol.encode_strings(["AAAAGAT", "CCCGACA", "TTTTCCC", "GGGGAAA"])
    out, keep = match_segments(codes, segments, lists)
    assert keep.tolist() == [True, True, True, False]
    assert mol.decode(out[:3], 7).tolist() == ["AAAAGAT", "CCCCACA", "AAAACCC"]
