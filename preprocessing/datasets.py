"""
What differs between datasets: runs, read layouts, barcode lists and cell annotations. No thresholds live here.

A layout gives each of cell, bc and umi as segments (mate, start, length, list name or None); a segment with a list
must match one of its entries. Anchors are the constant bases (mate, start, sequence) next to a barcode.
A library's runs are sequencing runs of one physical library, so their reads are pooled before UMIs are counted.
"""
DT_10X = {"cell": [(1, 0, 16, "tenx_dt")], "umi": [(1, 16, 12, None)]}
CAPTURE_10X = {"cell": [(1, 0, 16, "tenx_capture")], "umi": [(1, 16, 12, None)]}

LAYOUTS = {
    "lalanne_mrna": {**DT_10X, "bc": [(2, 0, 15, "mbc")], "anchors": [(2, 15, "TCGACAA")]},
    "lalanne_reporter": {**CAPTURE_10X, "bc": [(2, 0, 16, "obc")], "anchors": [(2, 16, "GCTT")]},
    # CRE barcode, then random barcode
    "zhao_mrna": {**DT_10X, "bc": [(2, 22, 8, "cre"), (2, 57, 24, None)],
                  "anchors": [(2, 14, "ACTGCGAT"), (2, 30, "AAGGAACC"), (2, 49, "GGTATCGC"), (2, 81, "GGCCGCTA")]},
    "zhao_reporter": {**CAPTURE_10X, "bc": [(2, 23, 8, "cre")], "anchors": [(2, 15, "GAGCTTGT"), (2, 31, "GCTTTAAG")]},
    "yin_mrna": {"cell": [(2, 78, 8, "round1"), (2, 48, 8, "round23"), (2, 10, 8, "round23")], "umi": [(2, 0, 10, None)],
                 "bc": [(1, 27, 10, "mpra")],
                 "anchors": [(1, 20, "TTCTAGA"), (1, 37, "CAGCTATA"), (2, 18, "GTGGCCGA"), (2, 40, "GTACGACT"),
                             (2, 56, "ATCCACGT"), (2, 70, "GACTGTGG")]},
    # bulk library: no cell
    "yin_dna": {"cell": [], "umi": [(2, 0, 10, None)], "bc": [(1, 0, 10, "mpra")], "anchors": [(1, 10, "CAGCTATA")]},
}

# library name -> (replicate, layout, sequencing runs)
LIBRARIES = {
    "lalanne": {
        **{f"{lane}_mrna": (rep, "lalanne_mrna", [run]) for lane, rep, run in [
            ("A1", "A", "SRR22252994"), ("A2", "A", "SRR22252993"), ("B1", "B", "SRR22252992"),
            ("B2", "B", "SRR22252991"), ("2B1", "2B", "SRR22252986"), ("2B2", "2B", "SRR22252985")]},
        **{f"{lane}_reporter": (rep, "lalanne_reporter", runs) for lane, rep, runs in [
            ("A1", "A", ["SRR22253002", "SRR22252998"]), ("A2", "A", ["SRR22253001", "SRR22252997"]),
            ("B1", "B", ["SRR22253000", "SRR22252996"]), ("B2", "B", ["SRR22252999", "SRR22252995"]),
            ("2B1", "2B", ["SRR22252988"]), ("2B2", "2B", ["SRR22252987"])]},
    },
    "zhao": {
        "rep1_mrna": ("rep1", "zhao_mrna", ["SRR32774341"]), "rep2_mrna": ("rep2", "zhao_mrna", ["SRR32774353"]),
        "rep1_reporter": ("rep1", "zhao_reporter", ["SRR21787461"]),
        "rep2_reporter": ("rep2", "zhao_reporter", ["SRR21787460"]),
    },
    "yin": {"rep1_mrna": ("rep1", "yin_mrna", ["SRR29278268"]), "dna": (None, "yin_dna", ["SRR29277640"])},
}

# FASTQ file number of each mate, where the archive also stores the sample index as a file
FASTQ_NUMBER = {"lalanne": {1: 2, 2: 3}, "zhao": {1: 1, 2: 2}, "yin": {1: 1, 2: 2}}

# run -> flowcell whose reads are ignored. The archived run for Zhao's replicate 2 reporter includes one flowcell of
# replicate 1: the same reads are in SRR21787461, and their cell barcodes match replicate 1's called cells.
EXCLUDED_FLOWCELL = {"SRR21787460": ":H3VVTBGXM:"}
