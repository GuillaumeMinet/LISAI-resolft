"""Benchmark preprocessing: preprocessing orchestration delegates to the existing pipeline engine."""
import io
from pathlib import Path

import numpy as np
import pytest
import tifffile

from lisai.application import (
    create_workspace, register_training_dataset_source, list_preprocess_pipelines,
    list_preprocess_config_sources, preview_preprocessing, run_preprocessing,
    list_prepared_inputs,
)
from lisai.preprocess.reporting import ConsolePreprocessReporter
from lisai.infra.paths import Paths
from lisai.data.dataset_registry import load_dataset_registry


@pytest.fixture
def benchmark(tmp_path):
    settings = create_workspace(tmp_path / "ws")
    register_training_dataset_source(
        settings=settings, dataset_name="benchmark", data_format="single",
        inputs=[(f"cell_{i}.tif", np.full((12, 12), i + 1, dtype=np.uint16)) for i in range(5)],
    )
    return settings


def _config(pipeline="single_recon"):
    return {"dataset_name": "benchmark", "pipeline": pipeline, "data_type": "recon",
            "fmt": "single", "pipeline_cfg": {}, "split": {"enabled": True,
                "mode": "manual", "manual": {"val": ["cell_3.tif"], "test": ["cell_4.tif"]}}}


def test_pipeline_discovery_and_template_preflight(benchmark):
    assert {item.name for item in list_preprocess_pipelines()} == {
        "single_recon", "paired_single_recon", "recon_timelapse_simple", "recon_mltpl_snr"}
    assert any(item.packaged and item.name.endswith("single_recon.yml")
               for item in list_preprocess_config_sources(benchmark))
    with pytest.raises(ValueError, match="CHANGEME"):
        preview_preprocessing("templates/single_recon.yml", settings=benchmark)


def test_preflight_does_not_write_and_manual_split_is_preserved(benchmark):
    settings = benchmark
    paths = Paths(settings)
    preview = preview_preprocessing(_config(), settings=settings)
    assert preview.source_items == 5
    assert preview.output_paths == (("main", "", "inp"),)
    assert preview.split_mode == "manual" and not preview.existing_output
    assert not preview.output_root.exists()
    reporter_stream = io.StringIO()
    result = run_preprocessing(preview, settings=settings,
                               reporter=ConsolePreprocessReporter(stream=reporter_stream))
    assert result.n_files == 5
    assert "status: success" in reporter_stream.getvalue()
    assert list_prepared_inputs(settings, "benchmark")[0].ready_for_training
    registry = load_dataset_registry(paths.dataset_registry_path())["benchmark"]
    assert registry["sources"]["recon"]["n_files"] == 5
    assert registry["split"]["recon"]["counts"] == {"train": 3, "val": 1, "test": 1}
    assert (preview.output_root / "train" / "c00.tif").is_file()
    assert (preview.output_root / "val" / "c03.tif").is_file()


def test_explicit_overwrite_and_stale_preview_protection(benchmark):
    settings = benchmark
    preview = preview_preprocessing(_config(), settings=settings)
    run_preprocessing(preview, settings=settings)
    before = (preview.output_root / "train" / "c00.tif").read_bytes()
    with pytest.raises(FileExistsError):
        run_preprocessing(preview, settings=settings)
    with pytest.raises(ValueError, match="Explicit overwrite confirmation"):
        run_preprocessing(preview, settings=settings, overwrite=True)
    with pytest.raises(ValueError, match="Explicit overwrite confirmation"):
        run_preprocessing(preview, settings=settings, overwrite=True,
                          approved_output_dir=settings.WORKSPACE_ROOT)
    assert (preview.output_root / "train" / "c00.tif").read_bytes() == before
    new_preview = preview_preprocessing(_config(), settings=settings)
    assert new_preview.existing_output
    run_preprocessing(new_preview, settings=settings, overwrite=True,
                      approved_output_dir=new_preview.output_root)
    assert (preview.output_root / "train" / "c00.tif").read_bytes() == before
    p = preview_preprocessing(_config(), settings=settings)
    input_path = p.source_files[0]
    tifffile.imwrite(input_path, np.zeros((12, 12), np.uint16))
    with pytest.raises(RuntimeError, match="changed since preview"):
        run_preprocessing(p, settings=settings)


def test_preprocess_config_revision_and_output_check(benchmark):
    settings = benchmark
    file = settings.PREPROCESS_CONFIG_DIR / "benchmark.yml"
    import yaml
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(yaml.safe_dump(_config()), encoding="utf-8")
    preview = preview_preprocessing("benchmark.yml", settings=settings)
    file.write_text(file.read_text() + "\n# updated\n")
    with pytest.raises(RuntimeError, match="configuration changed"):
        run_preprocessing(preview, settings=settings)
    with pytest.raises(ValueError, match="does not support"):
        preview_preprocessing({**_config(), "fmt": "timelapse"}, settings=settings)


@pytest.mark.parametrize("pipeline,format_,settings_data", [
    ("recon_timelapse_simple", "timelapse", {}),
    ("recon_mltpl_snr", "mltpl_snr", {"first_low_inp": True, "registration": False,
                                     "gt_types": ["snr0", "avg"]}),
])
def test_timelapse_pipelines_via_service(tmp_path, pipeline, format_, settings_data):
    settings = create_workspace(tmp_path / "ws")
    register_training_dataset_source(
        settings=settings, dataset_name="benchmark", data_format="timelapse",
        inputs=[(f"cell_{i}.tif", np.full((5, 12, 12), i + 1, dtype=np.uint16)) for i in range(5)],
    )
    cfg = _config(pipeline)
    cfg.update(fmt=format_, pipeline_cfg=settings_data)
    preview = preview_preprocessing(cfg, settings=settings)
    run_preprocessing(preview, settings=settings)
    options = list_prepared_inputs(settings, "benchmark")
    assert len(options) >= 1
    assert any(x.ready_for_training for x in options if x.role == "inp")
    assert all(x.val_count == 1 for x in options)
    if pipeline == "recon_mltpl_snr":
        by_key = {item.output_key: item for item in options}
        assert by_key["inp_single"].data_format == "single"
        assert by_key["inp_mltpl_snr"].data_format == "mltpl_snr"
        assert by_key["gt_avg"].role == "gt"
        assert by_key["gt_avg"].data_format == "single"
        assert by_key["gt_snr0"].data_format == "single"


def test_paired_pipeline_via_service(tmp_path):
    settings = create_workspace(tmp_path / "ws")
    paths = Paths(settings)
    root = paths.dataset_dump_dir(dataset_name="benchmark", data_type="recon")
    for folder in ("low", "high"):
        (root / folder).mkdir(parents=True)
        for index in range(5):
            tifffile.imwrite(root / folder / f"cell_{index}.tif",
                             np.full((12, 12), index + 1, np.uint16))
    register_training_dataset_source(settings=settings, dataset_name="benchmark", data_format="single")
    cfg = _config("paired_single_recon")
    cfg["pipeline_cfg"] = {"input_subfolder": "low", "gt_subfolder": "high", "registration": False}
    run_preprocessing(preview_preprocessing(cfg, settings=settings), settings=settings)
    options = list_prepared_inputs(settings, "benchmark")
    assert {x.output_key for x in options} == {"inp", "gt"}
    assert all(x.ready_for_training for x in options)


def test_random_and_reuse_splits_delegate_to_preprocess_backend(tmp_path):
    """Reuse the original manifest in another registered dataset with same source identities."""
    import yaml

    settings = create_workspace(tmp_path / 'ws')
    records = [(f'cell_{i}.tif', np.full((12, 12), i + 1, np.uint16)) for i in range(8)]
    for name in ('original', 'second'):
        register_training_dataset_source(settings=settings, dataset_name=name,
                                         data_format='single', inputs=records)
    original_cfg = {
        'dataset_name': 'original', 'pipeline': 'single_recon', 'data_type': 'recon',
        'fmt': 'single', 'pipeline_cfg': {},
        'split': {'enabled': True, 'mode': 'random',
                  'random': {'seed': 42, 'val_fraction': .25, 'test_fraction': .25}},
    }
    preview = preview_preprocessing(original_cfg, settings=settings)
    assert preview.split_mode == 'random'
    run_preprocessing(preview, settings=settings)
    paths = Paths(settings)
    manifest = paths.preprocess_log_path(dataset_name='original', data_type='recon')
    assert manifest.is_file()
    second_cfg = {
        **original_cfg,
        'dataset_name': 'second',
        'split': {'enabled': True, 'mode': 'reuse', 'reuse': {
            'manifest_path': str(manifest), 'match_by': 'source_relpath'}},
    }
    preview2 = preview_preprocessing(second_cfg, settings=settings)
    assert preview2.split_mode == 'reuse'
    run_preprocessing(preview2, settings=settings)
    manifest2 = paths.preprocess_log_path(dataset_name='second', data_type='recon')
    def split_assignments(path):
        body = yaml.safe_load(path.read_text())
        return {x['source_relpaths'][0]: x['split'] for x in body['items']}
    assert split_assignments(manifest) == split_assignments(manifest2)
    assert {x.test_count for x in list_prepared_inputs(settings, 'second')} == {2}


def test_preflight_config_dict_mutation_is_not_allowed(benchmark):
    preview = preview_preprocessing(_config(), settings=benchmark)
    preview.config['split']['manual']['val'] = ['cell_0.tif']
    with pytest.raises(RuntimeError, match='configuration changed since preview'):
        run_preprocessing(preview, settings=benchmark)


def test_unsplit_output_not_training_ready(tmp_path):
    settings = create_workspace(tmp_path / 'ws')
    register_training_dataset_source(
        settings=settings, dataset_name='unsplit', data_format='single',
        inputs=[(f'c{i}.tif', np.ones((12, 12), np.uint16)) for i in range(3)],
    )
    cfg = {**_config(), 'dataset_name': 'unsplit', 'split': {'enabled': False}}
    preflight = preview_preprocessing(cfg, settings=settings)
    assert any('Splitting disabled' in text for text in preflight.warnings)
    run_preprocessing(preflight, settings=settings)
    option, = list_prepared_inputs(settings, 'unsplit')
    assert not option.ready_for_training and option.val_count == 0
    assert any('No validation' in text for text in option.warnings)
