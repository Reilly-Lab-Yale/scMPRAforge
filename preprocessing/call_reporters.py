"""Which cells carry each reporter barcode, by crispat's Gaussian mixture guide caller (the method of Cell Ranger)."""
from multiprocessing import Pool

import anndata as ad
import numpy as np
import pandas as pd
from crispat.gauss import fit_em
from scipy.sparse import csc_matrix

MIN_UMIS = 3  # as in Cell Ranger; without it a barcode with only background is called in every cell that has 1 UMI


def _init(counts):
    global COUNTS
    COUNTS = counts


def _call(name):
    return fit_em(name, COUNTS, nonzero=False)


def call_reporters(counts, cells, cores=1):
    """
    counts: UMIs as a Series indexed by (cell_bc, bc), of one library. cells: every called cell of that library, since
    the cells without the barcode are part of the background. Returns a boolean for each row of counts.
    """
    barcodes = counts.index.get_level_values("bc").unique()
    row = pd.Index(cells).get_indexer(counts.index.get_level_values("cell_bc"))
    assert (row >= 0).all(), "counts of a cell that is not called"
    x = csc_matrix((counts.to_numpy(), (row, barcodes.get_indexer(counts.index.get_level_values("bc")))),
                   shape=(len(cells), len(barcodes)))
    data = ad.AnnData(x, obs=pd.DataFrame(index=list(cells)), var=pd.DataFrame(index=list(barcodes)))
    with Pool(cores, _init, (data,)) as pool:
        calls = pd.concat(pool.map(_call, barcodes, chunksize=20))
    called = pd.MultiIndex.from_frame(calls[["cell", "gRNA"]])
    return np.asarray(counts.index.isin(called) & (counts >= MIN_UMIS))
