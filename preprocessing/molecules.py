"""
Read pairs -> molecules, by the same rules for every library.

A molecule is one (cell barcode, reporter barcode, UMI) and its number of reads. Sequences are held as
2-bit integers (A=0 C=1 G=2 T=3, first base most significant), so a barcode of up to 32 nt fits in a uint64.
"""
import gzip
from itertools import islice
from multiprocessing import Pool

import numpy as np

MIN_BASE_QUALITY = 10  # Phred; applies to every barcode and UMI base
BASE_CODE = np.full(256, 4, np.uint8)
BASE_CODE[list(b"ACGT")] = range(4)
KEYS = ("cell", "bc", "umi")


def encode(matrix):
    """(n, length) matrix of base codes 0-3 -> n uint64."""
    assert matrix.shape[1] <= 32, f"{matrix.shape[1]} nt do not fit in 64 bits"
    out = np.zeros(len(matrix), np.uint64)
    for column in matrix.T:
        out = (out << np.uint64(2)) | column.astype(np.uint64)
    return out


def encode_strings(seqs):
    seqs = list(seqs)
    length = len(seqs[0])
    assert {len(s) for s in seqs} == {length}, "barcodes in one list must have one length"
    matrix = BASE_CODE[np.frombuffer("".join(seqs).encode(), np.uint8)].reshape(-1, length)
    assert matrix.max() < 4, "barcode list contains a base other than A, C, G, T"
    return encode(matrix)


def decode(codes, length):
    shifts = np.arange(2 * (length - 1), -1, -2, dtype=np.uint64)
    bases = (np.asarray(codes, np.uint64)[:, None] >> shifts) & np.uint64(3)
    return np.frombuffer(b"ACGT", "S1")[bases.astype(int)].view(f"S{length}").ravel().astype(str)


def tally(cell, bc, umi, reads):
    """Sum reads over identical (cell, bc, umi); returns arrays sorted by that key."""
    if len(cell) == 0:
        return {"cell": cell, "bc": bc, "umi": umi, "reads": reads}
    order = np.lexsort((umi, bc, cell))
    cell, bc, umi, reads = cell[order], bc[order], umi[order], reads[order]
    new = np.r_[True, (cell[1:] != cell[:-1]) | (bc[1:] != bc[:-1]) | (umi[1:] != umi[:-1])]
    start = np.flatnonzero(new)
    out = {"cell": cell[start], "bc": bc[start], "umi": umi[start], "reads": np.add.reduceat(reads, start)}
    assert out["reads"].sum() == reads.sum(), "tally changed the number of reads"
    return out


def _matrix(lines, width):
    """Stack byte strings into (n, width); short reads are padded with N / lowest quality."""
    return np.frombuffer(b"".join(s[:width].ljust(width, b"!") for s in lines), np.uint8).reshape(-1, width)


def _parse_chunk(args):
    chunks, layout, exclude = args
    segments = [(m, s, n) for key in KEYS for m, s, n in layout[key]]
    seq, qual = {}, {}
    for mate, chunk in chunks.items():
        lines = chunk.split(b"\n")
        width = max([s + n for m, s, n in segments if m == mate] +
                    [s + len(a) for m, s, a in layout["anchors"] if m == mate])
        seq[mate], qual[mate] = _matrix(lines[1:-1:4], width), _matrix(lines[3:-1:4], width)
    assert len({len(s) for s in seq.values()}) == 1, "mates have different numbers of reads"
    n = len(next(iter(seq.values())))
    anchored = np.ones(n, bool)
    for m, s, a in layout["anchors"]:
        anchored &= (seq[m][:, s:s + len(a)] == np.frombuffer(a.encode(), np.uint8)).all(1)
    kept = np.ones(n, bool)
    if exclude:
        headers = chunks[min(chunks)].split(b"\n")[0:-1:4]
        kept = np.array([exclude.encode() not in h for h in headers])
    anchored &= kept
    good = anchored.copy()
    for m, s, length in segments:
        good &= (qual[m][:, s:s + length] >= MIN_BASE_QUALITY + 33).all(1)
        good &= (BASE_CODE[seq[m][:, s:s + length]] < 4).all(1)
    n_good = int(good.sum())
    fields = [encode(np.hstack([np.empty((n_good, 0), np.uint8)] +
                               [BASE_CODE[seq[m][good, s:s + length]] for m, s, length in layout[key]])) for key in KEYS]
    return n, int(kept.sum()), int(anchored.sum()), n_good, tally(*fields, np.ones(n_good, np.int64))


def _open(path):
    return gzip.open(path, "rb") if str(path).endswith(".gz") else open(path, "rb", buffering=1 << 24)


def _batches(paths, layout, chunk_reads, cores, exclude):
    files = {mate: _open(p) for mate, p in paths.items()}
    while True:
        batch = []
        for _ in range(cores):
            chunks = {mate: b"".join(islice(f, 4 * chunk_reads)) for mate, f in files.items()}
            if not any(chunks.values()):
                break
            batch.append((chunks, layout, exclude))
        if not batch:
            return
        yield batch


def parse(paths, layout, cores=1, chunk_reads=1_000_000, max_reads=None, exclude=None):
    """
    paths: {mate number: FASTQ}. layout: cell, bc and umi are lists of (mate, start, length) that are joined in
    order; anchors is a list of (mate, start, sequence) that must match exactly. Reads whose header contains `exclude` are ignored.
    Returns (molecules, read counts at each step).
    """
    totals, parts = np.zeros(4, np.int64), []
    with Pool(cores) as pool:
        for batch in _batches(paths, layout, chunk_reads, cores, exclude):
            for *counts, molecules in pool.imap_unordered(_parse_chunk, batch):
                totals += counts
                parts.append(molecules)
            if max_reads and totals[0] >= max_reads:
                break
    molecules = tally(*(np.concatenate([p[k] for p in parts]) for k in (*KEYS, "reads")))
    qc = dict(zip(("reads", "reads_not_excluded", "reads_anchored", "reads_good_quality"), map(int, totals)))
    assert molecules["reads"].sum() == qc["reads_good_quality"], "reads lost while combining chunks"
    return molecules, qc


def match_to_list(codes, allowed, length):
    """
    Index into `allowed` for each code: an exact match, else the only entry one mismatch away, else -1.
    """
    order = np.argsort(allowed)
    ranked = allowed[order]
    assert (ranked[1:] != ranked[:-1]).all(), "barcode list has duplicates"
    unique, inverse = np.unique(codes, return_inverse=True)

    def find(query):
        at = np.minimum(np.searchsorted(ranked, query), len(ranked) - 1)
        return np.where(ranked[at] == query, at, -1)

    exact = find(unique)
    todo = np.flatnonzero(exact < 0)
    hit, n_hits = np.full(len(todo), -1), np.zeros(len(todo), int)
    for position in range(length):
        for change in (1, 2, 3):
            found = find(unique[todo] ^ np.uint64(change << (2 * position)))
            n_hits += found >= 0
            hit = np.where(found >= 0, found, hit)
    exact[todo] = np.where(n_hits == 1, hit, -1)
    return np.where(exact >= 0, order[exact], -1)[inverse]


def _groups(*columns):
    """Dense integer id for each distinct row of the columns."""
    order = np.lexsort(columns)
    new = np.zeros(len(order), bool)
    for c in columns:
        new[1:] |= c[order][1:] != c[order][:-1]
    out = np.empty(len(order), np.uint64)
    out[order] = np.cumsum(new)
    return out


def merge_umi_errors(m, umi_length):
    """
    Within a (cell, bc), fold a UMI into a neighbour one mismatch away that has at least 2n-1 reads, where n is its
    own read count (the directional rule of UMI-tools).
    """
    key = (_groups(m["cell"], m["bc"]) << np.uint64(2 * umi_length)) | m["umi"]
    order = np.argsort(key)
    key, reads = key[order], m["reads"][order]
    parent, best = np.arange(len(key)), np.zeros(len(key), np.int64)
    for position in range(umi_length):
        for change in (1, 2, 3):
            other = key ^ np.uint64(change << (2 * position))
            at = np.minimum(np.searchsorted(key, other), len(key) - 1)
            # equal counts happen only at 1 read each; the smaller UMI wins so that no two UMIs adopt each other
            wins = (key[at] == other) & (reads[at] >= 2 * reads - 1) & ((reads[at] > reads) | (other < key))
            wins &= reads[at] > best
            parent, best = np.where(wins, at, parent), np.where(wins, reads[at], best)
    while (parent[parent] != parent).any():
        parent = parent[parent]
    root = order[parent]
    return tally(m["cell"][root], m["bc"][root], m["umi"][root], reads)


def drop_minority_barcodes(m):
    """
    Keep a molecule only if it has more than half the reads of its (cell, UMI). One transcript carries one reporter
    barcode, so the others are PCR chimeras or barcode sequencing errors.
    """
    group = _groups(m["cell"], m["umi"]).astype(np.int64)
    keep = 2 * m["reads"] > np.bincount(group, m["reads"])[group]
    return {k: v[keep] for k, v in m.items()}


def read_floor(m, fraction=0.1):
    """
    Fewest reads a molecule needs: a tenth of the library's typical depth, which is the read-weighted median (half of
    all reads are in molecules at least this deep). Being relative, it holds for libraries sequenced to 1 read per
    molecule and to 10,000.
    """
    order = np.sort(m["reads"])
    cumulative = np.cumsum(order)
    typical = order[np.searchsorted(cumulative, cumulative[-1] / 2)]
    return max(1, int(np.ceil(fraction * typical)))


def clean(m, cells, umi_length):
    """Molecules of the given cells after UMI merging, the majority rule and the read floor; and counts at each step."""
    def record(step, m):
        qc[step] = {"molecules": len(m["reads"]), "reads": int(m["reads"].sum())}
        return m
    qc = {}
    record("all barcodes", m)
    keep = np.isin(m["cell"], cells)
    m = record("called cells", {k: v[keep] for k, v in m.items()})
    m = record("umi errors merged", merge_umi_errors(m, umi_length))
    m = record("minority barcodes dropped", drop_minority_barcodes(m))
    qc["read floor"] = read_floor(m)
    keep = m["reads"] >= qc["read floor"]
    return record("at or above read floor", {k: v[keep] for k, v in m.items()}), qc
