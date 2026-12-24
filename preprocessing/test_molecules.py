import gzip

import numpy as np
import pytest

import molecules as mol

LAYOUT = {"cell": [(1, 0, 4)], "umi": [(1, 4, 3)], "bc": [(2, 0, 3), (2, 5, 2)], "anchors": [(2, 3, "GG")]}


def table(rows):
    cell, bc, umi, reads = zip(*rows)
    return mol.tally(*(mol.encode_strings(x) for x in (cell, bc, umi)), np.array(reads))


def rows(m, lengths=(4, 5, 3)):
    return sorted(zip(*(mol.decode(m[k], n) for k, n in zip(mol.KEYS, lengths)), m["reads"].tolist()))


def fastq(path, reads, quals):
    with gzip.open(path, "wt") as f:
        f.writelines(f"@r{i}\n{s}\n+\n{q}\n" for i, (s, q) in enumerate(zip(reads, quals)))


def test_encode_round_trip():
    assert mol.decode(mol.encode_strings(["ACGTACGT", "TTTTTTTT"]), 8).tolist() == ["ACGTACGT", "TTTTTTTT"]
    assert mol.decode(mol.encode_strings(["T" * 32]), 32)[0] == "T" * 32


@pytest.mark.parametrize("chunk_reads", [1, 2, 100])
def test_parse(tmp_path, chunk_reads):
    #         kept        kept        no anchor   N in barcode  low quality  too short
    r1 = ["AAAACCC", "AAAACCC", "AAAACCC", "AAAACCC", "AAAACCC", "AAAACCC"]
    r2 = ["ACTGGTT", "ACTGGTT", "ACTGCTT", "ACNGGTT", "ACTGGTT", "ACTGGT"]
    q2 = ["IIIIIII", "III!!II", "IIIIIII", "IIIIIII", "IIIIII#", "IIIIII"]
    fastq(tmp_path / "1.gz", r1, ["I" * 7] * 6)
    fastq(tmp_path / "2.gz", r2, q2)
    m, qc = mol.parse({1: tmp_path / "1.gz", 2: tmp_path / "2.gz"}, LAYOUT, chunk_reads=chunk_reads)
    assert rows(m) == [("AAAA", "ACTTT", "CCC", 2)]
    assert qc == {"reads": 6, "reads_not_excluded": 6, "reads_anchored": 5, "reads_good_quality": 2}


def test_parse_ignores_excluded_flowcell(tmp_path):
    for mate, seqs in ((1, ["AAAACCC", "AAAAGGG"]), (2, ["ACTGGTT", "ACTGGTT"])):
        lines = [f"@r{i} M:1:{flowcell}:1\n{s}\n+\nIIIIIII\n" for i, (s, flowcell) in enumerate(zip(seqs, ("BAD", "GOOD")))]
        (tmp_path / f"{mate}.fastq").write_text("".join(lines))
    m, qc = mol.parse({1: tmp_path / "1.fastq", 2: tmp_path / "2.fastq"}, LAYOUT, exclude=":BAD:")
    assert rows(m) == [("AAAA", "ACTTT", "GGG", 1)]
    assert (qc["reads"], qc["reads_not_excluded"], qc["reads_good_quality"]) == (2, 1, 1)


def test_match_to_list():
    allowed = mol.encode_strings(["TTTT", "AAAA", "AACC"])
    # exact; one mismatch; one mismatch from two entries; two mismatches
    query = mol.encode_strings(["AACC", "TTTG", "AAAC", "TTGG"])
    assert mol.match_to_list(query, allowed, 4).tolist() == [2, 0, -1, -1]


def test_merge_umi_errors():
    m = table([("AAAA", "ACTTT", "CCC", 10), ("AAAA", "ACTTT", "CCG", 2),   # error of CCC
               ("AAAA", "ACTTT", "CGG", 1),                                # error of CCG, so ends at CCC
               ("AAAA", "ACTTT", "TTT", 9), ("AAAA", "ACTTT", "TTA", 8),   # both well supported
               ("AAAA", "GGGGG", "CCG", 2),                                # other barcode
               ("CCCC", "ACTTT", "AAA", 1), ("CCCC", "ACTTT", "AAC", 1)])  # tie at one read
    out = mol.merge_umi_errors(m, 3)
    assert rows(out) == [("AAAA", "ACTTT", "CCC", 13), ("AAAA", "ACTTT", "TTA", 8), ("AAAA", "ACTTT", "TTT", 9),
                         ("AAAA", "GGGGG", "CCG", 2), ("CCCC", "ACTTT", "AAA", 2)]
    assert out["reads"].sum() == m["reads"].sum()


def test_drop_minority_barcodes():
    m = table([("AAAA", "ACTTT", "CCC", 10), ("AAAA", "GGGGG", "CCC", 3),
               ("CCCC", "ACTTT", "CCC", 2), ("CCCC", "GGGGG", "CCC", 2)])
    assert rows(mol.drop_minority_barcodes(m)) == [("AAAA", "ACTTT", "CCC", 10)]


def test_read_floor_scales_with_depth():
    m = {"reads": np.array([1] * 50 + [20] * 10)}
    assert mol.read_floor(m) == 2
    assert mol.read_floor({"reads": m["reads"] * 1000}) == 2000
    assert mol.read_floor({"reads": np.ones(5, int)}) == 1


def test_clean():
    m = table([("AAAA", "ACTTT", "CCC", 100), ("AAAA", "ACTTT", "CCG", 1), ("AAAA", "GGGGG", "CCC", 5),
               ("AAAA", "GGGGG", "TTT", 9), ("CCCC", "ACTTT", "AAA", 80), ("GGGG", "ACTTT", "AAA", 80)])
    out, qc = mol.clean(m, mol.encode_strings(["AAAA", "CCCC"]), 3)
    assert rows(out) == [("AAAA", "ACTTT", "CCC", 101), ("CCCC", "ACTTT", "AAA", 80)]
    assert qc["read floor"] == 11
    assert [v["molecules"] for v in qc.values() if isinstance(v, dict)] == [6, 5, 4, 3, 2]
