"""Canonical schemas, legacy imports, and count-preserving conversion."""
import json
import pickle

import dask.dataframe as dd
import pandas as pd
import pytest

from scMPRAforge import core


def readwise():
    return pd.DataFrame({
        "rep_id": ["01"] * 3,
        "cell_bc": ["001", "001", "002"],
        "cell_type": ["NA"] * 3,
        "cre_id": ["cre1"] * 3,
        "mpra_bc": ["bc1"] * 3,
        "mpra_umi": ["u1", "u2", "u1"],
        "mpra_reads": [2, 3, 4],
        "transfection_bc": ["t1", "t1", "t2"],
        "transfection_umis": [2, 2, None],
        "transfection_reads": [5, 5, None],
        "dna_reads": [20, 20, 20],
    })


def obj(pdf, kind="mpra_readwise"):
    data = core.scMPRA_data()
    data.table_type = kind
    data.data = dd.from_pandas(pdf, npartitions=2)
    return data


def legacy(pdf):
    return pdf.rename(columns={"mpra_umi": "umi", "mpra_reads": "reads",
                               "mpra_umis": "umis_mpra_bc",
                               "transfection_umis": "umis_transfection_bc",
                               "transfection_reads": "reads_transfection_bc",
                               "dna_reads": "reads_DNA"})


@pytest.mark.parametrize("old_names", [False, True])
def test_tsv_conversion_and_parquet_roundtrip(tmp_path, old_names):
    pdf = readwise()
    path = tmp_path / "reads.tsv"
    (legacy(pdf) if old_names else pdf).to_csv(path, sep="\t", index=False)
    data = core.scMPRA_data.from_tsv(path)
    assert set(data.data.columns) == set(pdf.columns)
    data.read_wise_to_umi_wise(keep_reads=True)
    out = data.data.compute().sort_values("cell_bc").reset_index(drop=True)
    assert out["rep_id"].tolist() == ["01", "01"]
    assert out["cell_bc"].tolist() == ["001", "002"]
    assert out["cell_type"].tolist() == ["NA", "NA"]
    assert out["mpra_umis"].sparse.to_dense().tolist() == [2, 1]
    assert out["mpra_reads"].tolist() == [5, 4]
    assert out.loc[0, "transfection_umis"] == 2
    assert out.loc[0, "transfection_reads"] == 5
    assert pd.isna(out.loc[1, "transfection_umis"])
    assert pd.isna(out.loc[1, "transfection_reads"])
    assert out["dna_reads"].tolist() == [20, 20]
    data.set_coarse_reporter(pd.DataFrame({"rep_id": ["01", "01"],
                                         "cell_bc": ["001", "003"], "cre_id": ["cre1", "cre1"]}))
    dest = tmp_path / "data.scmpra"
    data.to_parquet(dest)
    members = json.loads((dest / "members.json").read_text())
    assert members["schema_version"] == 2
    assert (dest / "members.pkl").exists()
    disk = pd.read_parquet(dest / "data.parquet")
    assert not set(disk.columns).intersection(core.MPRA_LEGACY_COLUMNS)
    loaded = core.scMPRA_data.from_parquet(dest).validate()
    restored = loaded.data.compute().sort_values("cell_bc").reset_index(drop=True)
    pd.testing.assert_frame_equal(out, restored[out.columns])
    pd.testing.assert_frame_equal(data._coarse_reporter, loaded._coarse_reporter)


def test_readwise_conversion_without_reads_and_separate_integrations():
    pdf = readwise()
    pdf.loc[1, "mpra_umi"] = "u1"
    pdf.loc[1, "transfection_bc"] = "different_integration"
    data = obj(pdf)
    data.read_wise_to_umi_wise()
    out = data.data.compute()
    assert "mpra_reads" not in out
    assert "mpra_umi" not in out
    assert len(out) == 3
    assert out["mpra_umis"].sum() == 3


@pytest.mark.parametrize("column, value", [
    ("mpra_reads", None), ("mpra_reads", 0), ("mpra_reads", -1),
    ("mpra_reads", 1.5), ("mpra_reads", float("inf")), ("mpra_reads", "bad"),
    ("transfection_umis", -1), ("transfection_reads", 1),
    ("cell_bc", None), ("mpra_umi", ""),
])
def test_invalid_readwise_values_fail(column, value):
    pdf = readwise().astype({column: object})
    pdf.loc[0, column] = value
    with pytest.raises((AssertionError, ValueError, TypeError)):
        obj(pdf).validate()


@pytest.mark.parametrize("column, value", [
    ("transfection_umis", 3), ("transfection_reads", 6),
    ("dna_reads", 21), ("cell_type", "other"), ("cre_id", "other"),
])
def test_conflicting_annotations_fail_across_partitions(column, value):
    pdf = readwise()
    pdf.loc[1, column] = value
    with pytest.raises(AssertionError, match="conflicting"):
        obj(pdf).read_wise_to_umi_wise(True)


def test_duplicate_umi_is_rejected():
    pdf = readwise()
    pdf.loc[1, "mpra_umi"] = "u1"
    with pytest.raises(AssertionError, match="duplicate observation keys"):
        obj(pdf).read_wise_to_umi_wise()


@pytest.mark.parametrize("columns", [
    {"reads": [2, 3, 4]}, {"reads_mpra_bc": [2, 3, 4]},
    {"transfection_umi": ["x", "y", "z"]},
])
def test_ambiguous_or_unpaired_legacy_columns_rejected(tmp_path, columns):
    pdf = readwise().assign(**columns)
    path = tmp_path / "bad.tsv"
    pdf.to_csv(path, sep="\t", index=False)
    with pytest.raises(ValueError):
        core.scMPRA_data.from_tsv(path)


PREAMBLE = "##scmpra-version=2\n##source=GSE0000\n# free-text comment\n"


@pytest.mark.parametrize("name", ["reads.tsv", "reads.tsv.gz"])
def test_tsv_preamble_is_skipped_and_kept(tmp_path, name):
    pdf = readwise().assign(cre_id="peak#12")
    plain, path = tmp_path / "plain.tsv", tmp_path / name
    pdf.to_csv(plain, sep="\t", index=False)
    with core.fsspec.open(str(path), "wt", compression="infer") as f:
        f.write(PREAMBLE + plain.read_text())
    bare, data = core.scMPRA_data.from_tsv(plain), core.scMPRA_data.from_tsv(path)
    assert bare.metadata == {}
    assert data.metadata == {"tsv_preamble": {"scmpra-version": "2", "source": "GSE0000"}}
    got = data.data.compute()
    assert len(got) == len(pdf), f"preamble changed row count: {len(pdf)} -> {len(got)}"
    assert got["cre_id"].tolist() == ["peak#12"] * 3
    pd.testing.assert_frame_equal(got, bare.data.compute())


def test_tsv_preamble_spans_dask_blocks(tmp_path):
    pdf = pd.concat([readwise()] * 400, ignore_index=True)
    path = tmp_path / "big.tsv"
    path.write_text(PREAMBLE + pdf.to_csv(sep="\t", index=False))
    n, _, header = core._scan_mpra_tsv(path)
    blocks = dd.read_csv(path, blocksize=4096, skiprows=n, **core.MPRA_TSV_READ_KWARGS)
    assert blocks.npartitions > 1, f"expected several blocks, got {blocks.npartitions}"
    assert len(blocks) == len(pdf), f"row count across blocks: {len(pdf)} -> {len(blocks)}"
    assert list(blocks.columns) == header == list(pdf.columns)


def tsv_lines():
    return readwise().to_csv(sep="\t", index=False).splitlines()


@pytest.mark.parametrize("lines, message", [
    (["# comment", "##scmpra-version=2"] + tsv_lines(), "line 2: ##scmpra-version must be the first line"),
    (["##scmpra-version=3"] + tsv_lines(), "unsupported"),
    (["##scmpra-version=two"] + tsv_lines(), "unsupported"),
    (["##scmpra-version 2"] + tsv_lines(), "line 1: malformed key-value comment"),
    (["##source=a", "##source=b"] + tsv_lines(), "line 2: key 'source' given more than once"),
    (["##scmpra-version=2", ""] + tsv_lines(), "line 2: blank line"),
    (tsv_lines()[:2] + ["##note=mid"] + tsv_lines()[2:], "line 3: line begins with '#'"),
    (tsv_lines()[:2] + ["# comment"] + tsv_lines()[2:], "line 3: line begins with '#'"),
    (tsv_lines()[:2] + [""] + tsv_lines()[2:], "line 3: blank line"),
    (tsv_lines() + [""], "line 5: blank line"),
    (tsv_lines()[:3] + ["01\t003\tNA"], "line 4: 3 fields, but the header has 11"),
    (tsv_lines()[:3] + [tsv_lines()[3] + "\textra"], "line 4: 12 fields, but the header has 11"),
    (["# only a preamble"], "no column header"),
])
def test_tsv_syntax_errors_name_the_line(tmp_path, lines, message):
    path = tmp_path / "bad.tsv"
    path.write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError, match=message):
        core.scMPRA_data.from_tsv(path)


def test_tsv_declared_version_must_match_column_names(tmp_path):
    path = tmp_path / "bad.tsv"
    path.write_text("##scmpra-version=2\n" + legacy(readwise()).to_csv(sep="\t", index=False))
    with pytest.raises(ValueError, match="version 1 column names"):
        core.scMPRA_data.from_tsv(path)
    path.write_text("##scmpra-version=1\n" + legacy(readwise()).to_csv(sep="\t", index=False))
    assert len(core.scMPRA_data.from_tsv(path).data) == 3


def test_tsv_fields_are_literal(tmp_path):
    pdf = readwise().assign(cre_id=['"quoted', 'a"b', 'plain'], cell_type="NA")
    path = tmp_path / "quotes.tsv"
    path.write_text(pdf.to_csv(sep="\t", index=False, quoting=core.csv.QUOTE_NONE))
    got = core.scMPRA_data.from_tsv(path).data.compute()
    assert got["cre_id"].tolist() == ['"quoted', 'a"b', 'plain']
    assert got["cell_type"].tolist() == ["NA"] * 3


def test_tsv_trailing_empty_fields_are_missing_values(tmp_path):
    lines = tsv_lines()
    assert lines[3].endswith("\t\t20"), lines[3]
    path = tmp_path / "ok.tsv"
    path.write_text("\n".join(lines) + "\n")
    got = core.scMPRA_data.from_tsv(path).data.compute()
    assert pd.isna(got["transfection_umis"].iloc[2]) and got["dna_reads"].tolist() == [20, 20, 20]


def test_coarse_reporter_tsv_follows_the_same_syntax(tmp_path):
    detections = pd.DataFrame({"rep_id": ["01", "01"], "cell_bc": ["001", "002"], "cre_id": ["peak#12", "cre1"]})
    body = detections.to_csv(sep="\t", index=False)
    path = tmp_path / "u6.tsv"
    path.write_text(PREAMBLE + body)
    data = obj(readwise())
    data.set_coarse_reporter(path)
    assert len(data._coarse_reporter) == len(detections)
    assert sorted(data._coarse_reporter["cre_id"]) == ["cre1", "peak#12"]
    path.write_text(body + "01\t003\n")
    with pytest.raises(ValueError, match="line 4: 2 fields, but the header has 3"):
        data.set_coarse_reporter(path)
    path.write_text("##scmpra-version=2\n" + body.replace("cre_id", "cre_id\tumis_transfection_bc").replace(
        "peak#12", "peak#12\t1").replace("cre1\n", "cre1\t1\n"))
    with pytest.raises(ValueError, match="version 1 column names"):
        data.set_coarse_reporter(path)


def test_legacy_parquet_projection_and_pickle(tmp_path):
    pdf = pd.DataFrame({"rep_id": ["r"], "cell_type": ["t"],
                        "cre_id": ["c"], "umis_mpra_bc": [2], "reads_mpra_bc": [4]})
    dest = tmp_path / "legacy.scmpra"
    dest.mkdir()
    pdf.to_parquet(dest / "data.parquet", index=False)
    (dest / "members.json").write_text(json.dumps({"table_type": "mpra_umiwise"}))
    data = core.scMPRA_data.from_parquet(dest).validate()
    assert data.data.compute()["mpra_umis"].iloc[0] == 2
    projected = core._read_mpra_parquet(dest / "data.parquet", ["cell_type", "cre_id", "mpra_umis"])
    assert projected.columns.tolist() == ["cell_type", "cre_id", "mpra_umis"]
    assert projected["mpra_umis"].tolist() == [2]
    old = obj(pdf, "mpra_umiwise")
    restored = pickle.loads(pickle.dumps(old))
    assert "mpra_umis" in restored.data.columns
    assert "umis_mpra_bc" not in restored.data.columns


@pytest.mark.parametrize("bad", [None, -1, 1.5, "bad"])
def test_required_umi_counts_are_not_coerced_to_zero(bad):
    pdf = pd.DataFrame({"rep_id": ["r"], "cell_type": ["t"], "cre_id": ["c"], "mpra_umis": [bad]})
    with pytest.raises((ValueError, AssertionError)):
        obj(pdf, "mpra_umiwise").validate()


def test_anonymous_simulation_rows_are_not_deduplicated():
    pdf = pd.DataFrame({"rep_id": ["r"] * 2, "cell_type": ["t"] * 2,
                        "cre_id": ["c"] * 2, "mpra_umis": [0, 0]})
    data = obj(pdf, "mpra_umiwise").validate()
    assert len(data.data.compute()) == 2


def test_dna_counts_require_barcode():
    pdf = pd.DataFrame({"rep_id": ["r"], "cell_type": ["t"],
                        "cre_id": ["c"], "mpra_umis": [1], "dna_reads": [10]})
    with pytest.raises(ValueError, match="Malformed"):
        obj(pdf, "mpra_umiwise").validate()


def test_coarse_reporter_tsv_preserves_identifiers_and_deduplicates(tmp_path):
    path = tmp_path / "reporter.tsv"
    path.write_text("rep_id\tcell_bc\tcre_id\tumi\n01\t002\tNA\tu1\n01\t002\tNA\tu2\n")
    data = core.scMPRA_data()
    data.set_coarse_reporter(path)
    assert data._coarse_reporter.to_dict("records") == [{"rep_id": "01", "cell_bc": "002", "cre_id": "NA"}]


@pytest.mark.parametrize("extra", [
    {"transfection_umis": [0]}, {"transfection_reads": [None]},
    {"umis_transfection_bc": [-1]}, {"cell_bc": [None]}, {"cre_id": [""]},
])
def test_coarse_reporter_rejects_invalid_detections(extra):
    reporter = pd.DataFrame({"rep_id": ["r"], "cell_bc": ["c"], "cre_id": ["e"], **extra})
    with pytest.raises(AssertionError):
        core.scMPRA_data().set_coarse_reporter(reporter)


@pytest.mark.parametrize("old_names", [False, True])
@pytest.mark.parametrize("has_reporter", [False, True])
def test_simulation_worker_reads_both_schemas(tmp_path, old_names, has_reporter):
    pdf = pd.DataFrame({"cell_type": ["ct"] * 8,
                        "cre_id": ["reference"] * 4 + ["active"] * 4,
                        "mpra_umis": [0, 1, 2, 1, 0, 8, 9, 10]})
    source = tmp_path / "sim.scmpra"
    source.mkdir()
    (legacy(pdf) if old_names else pdf).to_parquet(source / "data.parquet", index=False)
    hs = core.HypothesisSet.from_dataframe(pd.DataFrame({
        "comparison_CRE": ["active"], "comparison_cell_type": ["ct"],
        "reference_CRE": ["reference"], "reference_cell_type": ["ct"],
    }))
    dest = tmp_path / "result.tsv"
    core._counts_test_worker(None, source, dest, hs, has_reporter,
                             core._mwu_row_fn, "mwu")
    actual = pd.read_csv(dest, sep="\t")
    expected_pdf = pdf if has_reporter else pdf[pdf["mpra_umis"] > 0]
    expected = core._mwu_row_fn(hs.to_dataframe().iloc[0].to_dict(),
                                core._build_mwu_counts_dict(expected_pdf))
    assert actual.loc[0, "p_value"] == pytest.approx(expected["p_value"])
    assert actual.loc[0, "fold_change"] == pytest.approx(expected["fold_change"])


def test_future_schema_version_is_rejected(tmp_path):
    data = obj(readwise())
    dest = tmp_path / "future.scmpra"
    data.to_parquet(dest)
    path = dest / "members.json"
    members = json.loads(path.read_text())
    members["schema_version"] = 999
    path.write_text(json.dumps(members))
    with pytest.raises(ValueError, match="Unsupported MPRA schema_version"):
        core.scMPRA_data.from_parquet(dest)
