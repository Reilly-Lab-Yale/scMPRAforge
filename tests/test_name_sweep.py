"""Canonical derived-count consumers."""
import pandas as pd
import pytest

from scMPRAforge import core


@pytest.mark.parametrize("name", ["mpra_umis_normalized", "normalized_umis_mpra_bc"])
def test_bootstrap_uses_normalized_counts_and_preserves_them(tmp_path, name):
    data = core.scMPRA_data()
    data.data = pd.DataFrame({"rep_id": ["r", "r"], "cell_bc": ["c1", "c2"],
                              "cell_type": ["ct", "ct"], "cre_id": ["reference", "active"],
                              "transfection_bc": ["t1", "t2"], "mpra_umis": [10, 20],
                              name: [0.5, 1.25]})
    data.table_type = "mpra_umiwise"
    hs = core.HypothesisSet.from_dataframe(pd.DataFrame({
        "comparison_CRE": ["active"], "comparison_cell_type": ["ct"],
        "reference_CRE": ["reference"], "reference_cell_type": ["ct"],
    }))
    bundle = core._bootstrap_build_bundle(hs, data)
    assert bundle["metric_col"] == "mpra_umis_normalized"
    assert sorted(bundle["integrations"]["value"]) == [0.5, 1.25]
    dest = tmp_path / "normalized.scmpra"
    data.to_parquet(dest)
    restored = core.scMPRA_data.from_parquet(dest)
    assert restored.data.compute()["mpra_umis_normalized"].tolist() == [0.5, 1.25]
    assert "normalized_umis_mpra_bc" not in restored.data.columns
