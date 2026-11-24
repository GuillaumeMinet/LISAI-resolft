"""Benchmark preprocessing: managed benchmark sources exist independently of preprocessing."""
from pathlib import Path

import numpy as np
import pytest
import tifffile

from lisai.application import (
    create_workspace, list_registered_sources, list_training_datasets,
    register_training_dataset_source,
)
from lisai.data.dataset_registry import load_dataset_registry
from lisai.infra.paths import Paths


def test_register_source_without_preprocessing_and_preserve_other_registry_metadata(tmp_path):
    settings = create_workspace(tmp_path / "workspace")
    paths = Paths(settings)
    pictures = [(f"img_{i}.tif", np.ones((12, 12), np.uint16) * i) for i in range(4)]
    source = register_training_dataset_source(
        settings=settings, dataset_name="benchmark", data_format="single",
        inputs=pictures, description="Reconstructed observations",
    )
    assert source.n_files == 4
    reg = load_dataset_registry(paths.dataset_registry_path())["benchmark"]
    assert reg["sources"]["recon"] == {"root": "dump/recon", "data_format": "single",
                                           "axes": "YX", "n_files": 4}
    assert reg["outputs"] == {} and reg["defaults"] == {}
    assert reg["description"] == "Reconstructed observations"
    entry = next(x for x in list_training_datasets(settings) if x.name == "benchmark")
    assert entry.source_data_types == ("recon",)
    assert entry.prepared_data_types == ()
    assert entry.quick_hdn_eligible is False
    assert list_registered_sources(settings, "benchmark")[0].n_files == 4
    with pytest.raises(FileExistsError, match="already registered"):
        register_training_dataset_source(settings=settings, dataset_name="benchmark",
                                         data_format="single")
    with pytest.raises(FileExistsError):
        register_training_dataset_source(settings=settings, dataset_name="benchmark",
                                         data_format="single", inputs=pictures)


def test_register_existing_nested_source_and_no_mutation_when_browsing(tmp_path):
    settings = create_workspace(tmp_path / "workspace")
    paths = Paths(settings)
    dataset = paths.dataset_dump_dir(dataset_name="paired", data_type="recon")
    for folder in ("low", "high"):
        (dataset / folder).mkdir(parents=True)
        for index in range(3):
            tifffile.imwrite(dataset / folder / f"image_{index}.tif", np.ones((8, 8), np.uint16))
    source = register_training_dataset_source(settings=settings, dataset_name="paired",
                                              data_format="single")
    assert source.n_files == 6
    before = paths.dataset_registry_path().read_bytes()
    entries = list_registered_sources(settings, "paired")
    assert entries[0].n_files == 6
    assert paths.dataset_registry_path().read_bytes() == before


def test_source_failure_has_no_registry_or_partial_import(tmp_path):
    settings = create_workspace(tmp_path / "workspace")
    paths = Paths(settings)
    with pytest.raises(ValueError, match="expected TYX"):
        register_training_dataset_source(settings=settings, dataset_name="bad",
                                         inputs=[("still.tif", np.ones((8, 8), np.uint16))])
    assert not paths.dataset_dir(dataset_name="bad").exists()
    assert not paths.dataset_registry_path().exists() or "bad" not in load_dataset_registry(paths.dataset_registry_path())
    with pytest.raises(ValueError, match="Source subfolder"):
        register_training_dataset_source(settings=settings, dataset_name="bad",
                                         source_subfolder="../outside")


def test_existing_legacy_entry_remains_source_compatible(tmp_path):
    settings = create_workspace(tmp_path / "workspace")
    paths = Paths(settings)
    from lisai.data.dataset_registry import save_dataset_registry
    save_dataset_registry({"legacy": {"usage": "training", "data_format": "single",
                                      "outputs": {"recon": [{"key": "main", "path": "", "role": "inp", "axes": "YX"}]} } },
                           paths.dataset_registry_path())
    before = paths.dataset_registry_path().read_bytes()
    assert list_registered_sources(settings, "legacy") == ()
    assert paths.dataset_registry_path().read_bytes() == before
