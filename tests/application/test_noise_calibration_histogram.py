"""NM-2 pairing and histogram contracts; no model is saved by these calls."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import tifffile

from lisai.application.noise_calibration import (
    HistogramOptions, ImagePair, accept_pairs, create_histogram, discover_tiffs,
    load_paired_images, plan_tiff_pairs, read_pair_preview,
)
from lisai.data.noise_model.core import (
    clip_crop_pair, make_noise_histogram, prepare_noise_model_data,
)


def _write(folder: Path, name: str, data: np.ndarray) -> Path:
    file = folder / name
    file.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(file, data)
    return file


def _images():
    rng = np.random.default_rng(45)
    reference = rng.normal(12, 2.0, (3, 12, 16)).astype(np.float32)
    observation = reference + rng.normal(0, 0.9, reference.shape).astype(np.float32)
    return reference, observation


def test_single_explicit_files_do_not_require_matching_names(tmp_path):
    a, b = _images()
    ref = _write(tmp_path, "high_snr.tif", a)
    noisy = _write(tmp_path, "noisy_image_900.tiff", b)
    for mode in ("exact", "partial", "name_sorting"):
        plan = plan_tiff_pairs(ref, noisy, strategy=mode)
        assert len(plan.proposals) == 1
        assert plan.proposals[0].observation == noisy
        pairs = accept_pairs(plan, {ref: noisy})
        x, y = load_paired_images(pairs)
        np.testing.assert_array_equal(x, a)
        np.testing.assert_array_equal(y, b)
        img_x, img_y, frames = read_pair_preview(pairs[0], frame=1)
        assert frames == 3
        np.testing.assert_allclose(img_x, a[1])
        np.testing.assert_allclose(img_y, b[1])


def test_exact_matching_ignores_tiff_extension_and_case_but_preserves_relative_folder(tmp_path):
    root1, root2 = tmp_path / "reference", tmp_path / "noisy"
    a, b = _images()
    ref = _write(root1, "sub/Cell_1.TIF", a[0])
    obs = _write(root2, "sub/cell_1.tiff", b[0])
    extra = _write(root2, "other/cell_1.tif", b[0])
    plan = plan_tiff_pairs(root1, root2)
    assert plan.proposals[0].observation == obs
    assert plan.unmatched_observations == (extra,)
    assert plan.display_name(ref, reference=True) == "sub/Cell_1.TIF"


def test_partial_matching_handles_role_tokens_but_requires_manual_resolution_of_ambiguity(tmp_path):
    a, b = _images()
    ref = _write(tmp_path / "r", "cell_01_gt.tif", a[0])
    obs = _write(tmp_path / "n", "cell_01_noisy.tif", b[0])
    other = _write(tmp_path / "n", "cell_01_obs.tif", b[0])
    plan = plan_tiff_pairs(tmp_path / "r", tmp_path / "n", strategy="partial")
    assert plan.proposals[0].status == "ambiguous"
    assert plan.proposals[0].observation is None
    assert set(plan.proposals[0].candidates) == {obs, other}
    assert accept_pairs(plan, {ref: other}) == (ImagePair(ref, other),)
    with pytest.raises(ValueError, match="Select at least one"):
        accept_pairs(plan, {ref: None})


def test_sorted_pairing_natural_order_and_unmatched_does_not_block(tmp_path):
    a, b = _images()
    root1, root2 = tmp_path / "r", tmp_path / "n"
    refs = [_write(root1, f"ref_{n}.tif", a[0]) for n in (10, 2, 1)]
    obs = [_write(root2, f"obs_{n}.tif", b[0]) for n in (5, 10)]
    plan = plan_tiff_pairs(root1, root2, strategy="name_sorting")
    assert [p.reference.name for p in plan.proposals] == ["ref_1.tif", "ref_2.tif", "ref_10.tif"]
    assert [p.observation.name if p.observation else None for p in plan.proposals] == [
        "obs_5.tif", "obs_10.tif", None]
    pairs = accept_pairs(plan, {p.reference: p.observation for p in plan.proposals})
    assert len(pairs) == 2
    with pytest.raises(ValueError, match="more than once"):
        accept_pairs(plan, {refs[0]: obs[0], refs[1]: obs[0]})



def test_multiple_explicit_tiffs_exact_and_partial_pairing(tmp_path):
    a, b = _images()
    reference = [
        _write(tmp_path / "ref", "cell_10.tif", a[0]),
        _write(tmp_path / "ref", "cell_2.tif", a[0]),
    ]
    observation = [
        _write(tmp_path / "noisy", "cell_2.tiff", b[0]),
        _write(tmp_path / "noisy", "cell_10.tif", b[0]),
    ]
    plan = plan_tiff_pairs(reference, observation, strategy="exact")
    assert [(p.reference.stem, p.observation.stem) for p in plan.proposals] == [
        ("cell_2", "cell_2"), ("cell_10", "cell_10")]
    assert len(accept_pairs(plan, {p.reference: p.observation for p in plan.proposals})) == 2
    assert plan.display_name(reference[0], reference=True) == "cell_10.tif"

    role_named = [
        _write(tmp_path / "noisy", "cell_2_noisy.tif", b[0]),
        _write(tmp_path / "noisy", "cell_10_obs.tif", b[0]),
    ]
    partial = plan_tiff_pairs(reference, role_named, strategy="partial")
    assert [p.observation.stem for p in partial.proposals] == [
        "cell_2_noisy", "cell_10_obs"]


def test_multi_file_selection_name_sorting_and_unmatched(tmp_path):
    a, b = _images()
    refs = [_write(tmp_path, f"ref{n}.tif", a[0]) for n in (10, 1, 2)]
    obs = [_write(tmp_path, f"obs{n}.tif", b[0]) for n in (20, 3)]
    plan = plan_tiff_pairs(refs, obs, strategy="name_sorting")
    assert [p.reference.name for p in plan.proposals] == ["ref1.tif", "ref2.tif", "ref10.tif"]
    assert [p.observation.name if p.observation else None for p in plan.proposals] == [
        "obs3.tif", "obs20.tif", None]
    assert len(accept_pairs(plan, {p.reference: p.observation for p in plan.proposals})) == 2


def test_multi_file_selection_rejects_duplicate_and_non_tiff_files(tmp_path):
    a, _ = _images()
    ref = _write(tmp_path, "cell.tif", a[0])
    with pytest.raises(ValueError, match="more than once"):
        discover_tiffs([ref, ref])
    with pytest.raises(ValueError, match="at least one"):
        discover_tiffs([])
    bad = tmp_path / "not_a_tiff.txt"
    bad.write_text("text", encoding="utf-8")
    with pytest.raises(ValueError, match="existing TIFF"):
        discover_tiffs([bad])
    # File-list sources can also be paired against a folder.
    noisy = _write(tmp_path / "obs", "cell.tif", a[0])
    plan = plan_tiff_pairs([ref], tmp_path / "obs")
    assert plan.proposals[0].observation == noisy


def test_invalid_sources_and_shapes_fail_without_scientific_quality_gates(tmp_path):
    with pytest.raises(FileNotFoundError):
        discover_tiffs(tmp_path / "absent")
    _write(tmp_path / "r", "a.tif", np.ones((12, 14), np.float32))
    _write(tmp_path / "n", "a.tif", np.ones((12, 15), np.float32))
    plan = plan_tiff_pairs(tmp_path / "r", tmp_path / "n")
    with pytest.raises(ValueError, match="incompatible shapes"):
        load_paired_images(accept_pairs(plan, {p.reference: p.observation for p in plan.proposals}))


def test_histogram_matches_existing_scientific_backend(tmp_path):
    a, b = _images()
    pair = ImagePair(_write(tmp_path, "a.tif", a), _write(tmp_path, "b.tif", b))
    options = HistogramOptions(norm_sig_to_obs=True, normalize_everything=True,
                               clip=-1.0, crop_size=(10, 12), histogram_bins=12)
    result = create_histogram([pair], options=options)
    clipped_ref, clipped_obs = clip_crop_pair(a, b, clip=options.clip, crop_size=options.crop_size)
    prep = prepare_noise_model_data(list(clipped_ref), list(clipped_obs), noise_level=0,
                                    norm_sig_to_obs=True, normalize_everything=True, clip=-1.0)
    expected = make_noise_histogram(prep, bins=12)
    np.testing.assert_allclose(result.histogram, expected)
    assert result.norm_prm == prep.norm_prm
    assert result.histogram.shape == (3, 12, 12)
    assert result.frame_count == 3
    assert result.spatial_shape == (10, 12)
    assert not list(tmp_path.glob("GMM.npz"))


def test_histogram_worker_outputs_only_private_transport_files(tmp_path):
    a, b = _images()
    ref = _write(tmp_path, "r.tif", a)
    obs = _write(tmp_path, "o.tif", b)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    request = {
        "schema_version": 1,
        "operation": "histogram",
        "pairs": [{"reference": str(ref), "observation": str(obs)}],
        "options": asdict(HistogramOptions(histogram_bins=16)),
    }
    request_file = scratch / "request.json"
    request_file.write_text(json.dumps(request), encoding="utf-8")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[2] / "src")
    proc = subprocess.run([sys.executable, "-m", "lisai.application.noise_calibration_worker",
                           str(request_file), str(scratch)], env=env, capture_output=True, text=True,
                          timeout=60)
    assert proc.returncode == 0, proc.stderr
    assert "Histogram created" in proc.stdout
    actual = np.load(scratch / "histogram.npy", allow_pickle=False)
    expected = create_histogram([ImagePair(ref, obs)], options=HistogramOptions(histogram_bins=16))
    np.testing.assert_allclose(actual, expected.histogram)
    assert (scratch / "histogram_result.json").exists()
    assert not (tmp_path / "GMM.npz").exists()
    assert not (tmp_path / "calibration.json").exists()
