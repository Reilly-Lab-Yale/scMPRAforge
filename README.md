# introdution

(take from abstract)

- Find the preprint HERE
- Find the data zenodo HERE (dump of /gpfs/gibbs/pi/reilly/tabula_data)
- Find the github archival zenodo HERE

Skip down to "install" to get started!

This repository is organzied as follows:
```

├── docs					# documentation
├── notebooks				# jupyter notebooks
│   ├── object_creation		# creates objects from scMPRA data
│   ├── results				# figures and numerical results
│   └── preprocessing		# preprocesses emperical scMPRA data
└── scMPRAforge				# the package proper
    ├── vingettes			# notebooks demonstrating the use of the package
    ├── presets				# presets to be distributed with the package
    └── tests				# tests
```

"scMPRAforge" contains the actual pacakge

"Preprocessing" processes emperical data for "object_creation".

"object_creation" creates and saves several python objects (`ortho`, `scMPRA_data`, `Bounds` and similar) useful in multiple analyses run in "results". Intermediate values are not distributed. Simulated datasets & processed emperical datasets are distributed separately, as `.scmpra` files on a data zenodo **LINK**. Bounds objects are stored in presets directory in main package.

"results" contains notebooks generating results in the paper. This includes figure panels and numbers. 

# key assumptions
(move to paper)
1. Though ideally we would model each barcode (like the approach in MPRAmodel) for greater statistical power, the sparse nature of scMPRA data means that we won't be able to do this. Not that the barcodes are retained, just not modeled separaately. 
2. Removal of "false zeroes" through clonotype analysis and transfection reporters is part of pre-processing. 
3. We are interested in changes in CRE activity within and between cell-types


# install

```
pip install scMPRAforge
```

scMPRAforge requires Python 3.11 or 3.12. The import name is case-sensitive:

```python
import scMPRAforge
```

For development installs from a checkout:

```
pip install -e .
```

To reproduce the environment the published fits were made in, build from the
pinned spec rather than resolving fresh:

```
micromamba create -f environment.yml -p /path/to/env
/path/to/env/bin/pip install -e .
```

Two compatibility constraints are worth knowing:

- **numpy must be 2.x.** Saved ortho objects are numpy-2 pickles and raise
  `ModuleNotFoundError: No module named 'numpy._core'` under numpy 1.x.
- **`tf-keras` is required** and is installed automatically with scMPRAforge.
  It provides the Keras 2 API that tensorzinb builds on.

Barcode clustering (`utils.bcs_to_lut`) needs `umi_tools`, which is an
optional extra rather than a dependency: it publishes no PyPI wheels and its
sdist does not build on current setuptools. Install it from conda if you need
it -- most users dedup during upstream processing instead.

```
conda install -c bioconda umi_tools
```

The zero-inflated solver is
[tensorzinb-plusplus](https://github.com/saarantras/tensorzinb-plusplus), a
maintained fork of [tensorzinb](https://github.com/wanglab-georgetown/tensorzinb)
adding TensorFlow 2.16+ support, sparse design matrices and per-observation
weights. It installs from PyPI as a normal dependency.

## GPU and platform notes

On Apple silicon, the standard PyPI installation provides the TensorFlow
dependency needed for CPU execution. GPU acceleration is optional and
platform-specific.

At this point, it may work fine. However some environments (such as mccleary gpu nodes) may require some more fnagling to get GPU accel working. Perform the following:

For McCleary:
```
conda install cudatoolkit=11.2 cudnn=8.1.0
echo 'export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$CONDA_PREFIX/lib/' > $CONDA_PREFIX/etc/conda/activate.d/env_vars.sh
```

For Bouchet: 
```
conda install cudatoolkit=11.3.1 cudnn=8.2.1
# Store system paths to cuda libraries for gpu communication
mkdir -p $CONDA_PREFIX/etc/conda/activate.d
echo 'export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$CONDA_PREFIX/lib/' > $CONDA_PREFIX/etc/conda/activate.d/env_vars.sh
```

then deactivate, activate, and test with (must be on gpu node)
```
python3 -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```

If you see a device, you're good to go.

(adapted from [mccleary docs](https://docs.ycrc.yale.edu/clusters-at-yale/guides/tensorflow/))

# supplementary conda environments

The above is sufficient for you to use the package, but recapitulating some of the preprocessing steps & results from the paper require other conda environments. 
Fill in 
- [ ] biopython (used for some data carpentry and single cell processing steps)
- [ ] parse_scanpy (used for scanpy : particular scanpy version particularly important to get same leiden clustering)
- [ ] speedracer (used for some rapid text-processing steps)
- [ ] doc (used to produce documentation)

# Data formats

This section describes the various standard tabular formats used internally.

## `.scmpra` file format

`.scmpra` paths are directories written by `scMPRA_data.to_parquet(...)`.
They contain:
- `data.parquet/` (gzip-compressed parquet dataset for `scMPRA_data.data`)
- `members.json` (serialized object members other than `.data`)

## MPRA data formatting

Note that most of our code does not *require* that any of the barcode sequences should be actual nucleotide sequences. So you can replace them with, for example, numerical combinatorial barcoding sub-barcode ID strings with no consequence. The exception is barcode-deduplication. 



(Collapsing cells, replicates, and MPRA barcodes is not meaningful for us, since this would collapse what we believe to be true biological samples. However we may frequently *summarize* (e.g. compute mean UMIs per cell, or model a distribution where all UMI count originating from one CRE in one cell-type (regardless of MPRA barcode) are considered to have come from one triplicate of zinb parameters).

In memory, dataframes use named columns with dummy row-indicies. 

scMPRA data can be umi-wise or read-wise.

UMI = unique molecular identifier

**Read-wise** (one row per MPRA UMI)
| Column name        | Type             | Description                                             | Mandatory? |
| ------------------ | ---------------- | ------------------------------------------------------- | ---------- |
| cell_bc            | str (nucleotide) | cell barcode                                            | T          |
| rep_id             | str              | replicate id                                            | T          |
| cre_id             | str              | CRE id or name                                          | T          |
| cell_type          | str              | cell-type                                               | T          |
| mpra_bc            | str (nucleotide) | MPRA reporter barcode                                   | T          |
| mpra_umi           | str (nucleotide) | MPRA UMI (identifier)                                   | T          |
| mpra_reads         | int              | number of MPRA reads for this UMI (>= 1)                | T          |
| transfection_bc    | str (nucleotide) | transfection barcode                                    | F          |
| transfection_umis  | int              | number of transfection reporter UMIs                    | F          |
| transfection_reads | int              | number of transfection reporter reads                   | F          |
| dna_reads          | int              | DNA library reads (for MPRA barcode)                    | F          |

**UMI-wise** (one row per observation; counts summed across UMIs)
| Column name        | Type             | Description                                             | Mandatory? |
| ------------------ | ---------------- | ------------------------------------------------------- | ---------- |
| cell_bc            | str (nucleotide) | cell barcode                                            | F (~T for empirical data) |
| rep_id             | str              | replicate id                                            | T          |
| cre_id             | str              | CRE id or name                                          | T          |
| cell_type          | str              | cell-type                                               | T          |
| mpra_bc            | str (nucleotide) | MPRA reporter barcode                                   | F (recommended; required with dna_reads) |
| mpra_umis          | int              | number of MPRA UMIs                                     | T          |
| mpra_reads         | int              | number of MPRA reads, summed across all UMIs            | F          |
| transfection_bc    | str (nucleotide) | transfection barcode                                    | F          |
| transfection_umis  | int              | number of transfection reporter UMIs                    | F          |
| transfection_reads | int              | number of transfection reporter reads                   | F          |
| dna_reads          | int              | DNA library reads (for MPRA barcode)                    | F          |

Names are signal-first (`mpra_*`, `transfection_*`, `dna_*`) and shared between
the two schemas. The one deliberate difference is `mpra_umi` (a UMI identifier,
read-wise) versus `mpra_umis` (a UMI count, UMI-wise). Columns outside these
lists are rejected on save.

Tables written under the earlier column names (`umi`, `reads`, `umis_mpra_bc`,
`reads_mpra_bc`, `umis_transfection_bc`, `reads_transfection_bc`, `reads_DNA`)
are still read: they are renamed on load (`MPRA_LEGACY_COLUMNS` in `core.py`).
A per-row transfection UMI identifier (`transfection_umi`) is not accepted,
because reporter molecules cannot be paired with MPRA UMI rows; supply a count
in `transfection_umis`, or use `set_coarse_reporter()` for CRE-level detections.

#### scMPRA TSV format, version 2

This section defines the file format on its own terms, independent of any
software that reads or writes it. Two kinds of table use it: MPRA count tables
(read-wise or UMI-wise, columns as listed above) and coarse reporter tables
(columns `rep_id`, `cell_bc`, `cre_id`).

A conforming file satisfies every statement below.

1. **Text.** The file is UTF-8 text in which every line ends with a line feed.
   No line is empty. The file as a whole may be gzip-compressed.
2. **Structure.** The file is a preamble of zero or more lines, followed by
   one header line, followed by zero or more record lines.
3. **Preamble.** Every preamble line is a comment, beginning with `#`. A
   comment of the form `##key=value`, where `key` matches
   `[A-Za-z][A-Za-z0-9_.-]*` and `value` is the remainder of the line, records
   a key-value pair. No key occurs in more than one pair. Any other comment
   carries no meaning.
4. **Version.** The pair `##scmpra-version`, when present, is the first line
   of the file and records the format version; `##scmpra-version=2` identifies
   this version. It is optional.
5. **Reserved keys.** Keys beginning with `scmpra-` are reserved for use by
   this and future versions of the specification; version 2 defines only
   `scmpra-version`. A pair with any other key is application-defined and does
   not alter the meaning of the table.
6. **Header.** The header is the first line that does not begin with `#`. It
   consists of column names separated by single tab characters. Each name is
   one defined for the table, and no name occurs twice.
7. **Records.** Every line after the header is a record. A record has exactly
   as many tab-separated fields as the header has column names, and does not
   begin with `#`.
8. **Fields.** A field is literal text. There is no quoting and no escaping,
   so a field cannot contain a tab or a line feed, and characters such as `#`
   and `"` within a field are ordinary data. An empty field denotes a missing
   value; no other text does.
9. **Versioning.** A change that alters the meaning of any file conforming to
   this version is made only under a new version number.

```
##scmpra-version=2
##note=an application-defined key-value pair
# a comment
cell_bc	rep_id	cre_id	cell_type	mpra_bc	mpra_umis
AAACCCAT	R1	peak#12	K562	ACGTACGT	3
```

(Though MPRA barcodes cannot be modeled individually, its undersierable to sum across to remove them : since this would inflate strength estimates of CREs with more MPRA barcodes)

Simulated UMI-wise data doesn't currently require cell barcode. 

`scMPRA_data.from_tsv(...)` enforces the spec strictly: required columns must be present and extra columns are rejected.

Note that DNA is treated as constant for a given CRE : it's never reduced on account of certain MPRA barcodes being present in certain cells.
This keeps it as a totally exogenous source of information, far from the vicissitudes of single-cell sequencing...

Also note that all these strings are really factors / categorical data, and will be treated as such. 

 ## Hypothesis formatting
 A hypothesis set is a table with the following format:

| Column name          | Type | Description    | Mandatory? |
| -------------------- | ---- | -------------- | ---------- |
| comparison_CRE       | str  | CRE id or name | T          |
| comparison_cell_type | str  | cell-type      | T          |
| reference_CRE        | str  | CRE id or name | F          |
| reference_cell_type  | str  | cell-type      | F          |
| meta                 | str  | metadata       | F          |

- If no reference CRE is provided, the package will assume that we are comparing to zero (looking for any activity at all). 
- A row that contains only one of reference_CRE, reference_cell_type is considered malformed. 
- For assessing variant effects, we recommend the convention that reference columns refer to the reference allele, and comparison columns refer to the alternate allele.
- The metadata column can also be used to paint plots, so a categorical like "negative_control", "positive_control", "emvar", "putative-brain-specific" or similar would work well. No strict requirements: modify names as suits your experimental design.

A result table is the same as a hypothesis table with the following additional columns:

| Column name    | Type  | Description                                            | Mandatory? |
| -------------- | ----- | ------------------------------------------------------ | ---------- |
| test_type      | str   | which test was performed                               | T          |
| test_statistic | float | the test-statistic for that test                       | T          |
| p_value        | float | type 1 error probability                               | T          |
| fold_change    | float | between ref and comparison                             | T          |
| bh_p           | float | benjamini hochberg corrected p-value                   | T          |
| flattened      | bool  | whether the CRE was flattened due to insufficient UMIs | T          |

- NOTE: for tiny pvalues where floating point sizes require rounding p, the exact value of this epsilon will depend on the computer hardware/architecture that you are operating on. 
  ```
   eps = np.finfo(float).tiny  # ~1e-308
   p = max(1.0 - chi2.cdf(z*z, 1), eps)
  ```

## Ground-truth formatting
These tables store made-up ground truth, for the purposes of simulation. 
| Column name | Type  | Description                           |
|-------------|-------|---------------------------------------|
| cell_type   | str   | cell-type                             |
| cre_id      | str   | CRE id or name                        |
| true_mean   | float | Ground-truth # MPRA barcode UMIs/cell |

## MPRA library table

| Column name | Type                | Description                       | Mandatory? |
|-------------|---------------------|-----------------------------------|------------|
| cre_id      | string              | CRE id or name                    | T          |
| mpra_bc     | string (nucleotide) | MPRA reporter barcode             | T          |
| abundance   | float               | Relative abundance in DNA library | T          |

Abundance column must sum to 1. It can be defined in different ways, but in most cases will be (reads MPRA barcode)/(total MPRA barcode reads)

