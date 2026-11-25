"""Config-driven Train & Restore on persistent, unregistered quick snapshots.

This module performs preflight, writes an immutable *generated* training YAML,
resolves completed run IDs and restores recordings. It does not own a training
process: callers run the returned SavedTrainingPlan with the normal
``training_command`` / ``TrainingSession`` infrastructure.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import yaml

from lisai.config.settings import Settings
from lisai.infra.paths import Paths
from lisai.model_sources import RunRef

from .config_editor import managed_training_config_path, validate_training_yaml_text
from .noise_models import noise_model_normalization_warning
from .quick_snapshots import QuickTrainingSnapshot, load_quick_training_snapshot
from .training import SavedTrainingPlan, plan_for_training_config

_GENERATED = "_quick"
_PROVENANCE_KIND = "lisai_quick_train_restore"


@dataclass(frozen=True)
class QuickTrainingRequest:
    snapshot_name: str
    source_config: Path | None = None
    experiment_name: str | None = None
    split_seed: int | None = None
    split_ratios: Mapping[str, float] | None = None
    restore_after_training: bool = True
    config_text: str | None = None
    source_ref: str | None = None


@dataclass(frozen=True)
class QuickTrainingPreflight:
    request: QuickTrainingRequest
    effective_config: dict[str, Any]
    effective_config_path: Path
    split_preview: dict[str, Any]
    changes: dict[str, dict[str, Any]]
    source_revision: str
    snapshot_revision: str
    effective_revision: str
    warnings: tuple[str, ...]
    workspace_root: Path
    config_root: Path
    authored_revision: str = ""


@dataclass(frozen=True)
class RestorePlan:
    run_id: str
    run_dir: Path
    snapshot: QuickTrainingSnapshot
    checkpoint: str
    output_dir: Path
    manifest_path: Path


@dataclass(frozen=True)
class RestoreResult:
    plan: RestorePlan
    completed: tuple[Path, ...]
    skipped: tuple[Path, ...]
    failures: dict[str, str]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_experiment_name(value: str) -> str:
    from .quick_snapshots import _safe_component

    return _safe_component(value, label="experiment name")


def _section(cfg: dict, name: str) -> dict:
    result = cfg.get(name)
    if result is None:
        result = {}
        cfg[name] = result
    if not isinstance(result, dict):
        raise ValueError(f"Training YAML section {name!r} must be a mapping.")
    return result


def _put(cfg: dict, changes: dict, dotted: str, value: Any) -> None:
    section, field = dotted.split(".", 1)
    current = _section(cfg, section)
    old = deepcopy(current.get(field))
    if old != value:
        changes[dotted] = {"before": old, "after": deepcopy(value)}
    current[field] = deepcopy(value)


def _new_generated_path(settings: Settings, snapshot_name: str, exp_name: str) -> Path:
    root = Path(settings.TRAINING_CONFIG_DIR) / _GENERATED / snapshot_name
    for number in range(1, 10000):
        suffix = "" if number == 1 else f"_{number:03d}"
        path = managed_training_config_path(settings, root / f"{exp_name}{suffix}.yml")
        if not path.exists():
            return path
    raise FileExistsError(f"Too many generated quick configs for {snapshot_name!r} / {exp_name!r}.")


def _snapshot_input(snapshot: QuickTrainingSnapshot) -> str:
    return snapshot.input_dir.relative_to(snapshot.dataset_dir).as_posix()


def _training_yaml_source(
    request: QuickTrainingRequest, settings: Settings,
) -> tuple[dict, str, str, Path | None]:
    """Load a quick recipe from a saved file or authoritative working YAML.

    Path-only requests preserve the file-backed source-byte revision.
    A supplied config_text is authoritative; source_config then serves only as provenance
    and is independently revision-checked before launching a job.
    """
    from lisai.config.catalog import validate_training_config_dict
    from lisai.config.io.metadata import strip_config_metadata

    source: Path | None = None
    source_revision: str | None = None
    if request.source_config is not None:
        source = managed_training_config_path(settings, request.source_config)
        if source.relative_to(Path(settings.TRAINING_CONFIG_DIR).resolve()).parts[0] == _GENERATED:
            raise ValueError("Select an existing user-authored YAML, not a generated quick config.")
        if not source.is_file():
            raise FileNotFoundError(f"Training configuration not found: {source}")
        source_bytes = source.read_bytes()
        source_revision = hashlib.sha256(source_bytes).hexdigest()
    elif request.config_text is None:
        raise ValueError("Supply source_config or config_text for quick training.")

    if request.config_text is not None:
        if not isinstance(request.config_text, str) or not request.config_text.strip():
            raise ValueError("Working training configuration must be nonempty YAML text.")
        text = request.config_text
    else:
        assert source is not None
        text = source_bytes.decode("utf-8")
    authored_revision = hashlib.sha256(text.encode("utf-8")).hexdigest()
    try:
        loaded = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid training YAML: {exc}") from exc
    if not isinstance(loaded, dict):
        raise ValueError("Training configuration must be a YAML mapping.")
    body = strip_config_metadata(loaded)
    if (body.get("experiment") or {}).get("mode", "train") != "train":
        raise ValueError("Train & Restore only accepts a fresh-training YAML (mode=train).")
    if (body.get("data") or {}).get("paired") or (body.get("data") or {}).get("target"):
        raise ValueError("Quick training requires unpaired recordings, not a supervised target.")
    if (body.get("model") or {}).get("architecture") != "lvae":
        raise ValueError("Train & Restore requires an LVAE model configuration.")
    validate_training_config_dict(body)
    return body, source_revision or authored_revision, authored_revision, source


def preview_quick_training(
    request: QuickTrainingRequest, *, settings: Settings,
) -> QuickTrainingPreflight:
    """Side-effect-free preflight with exact file-level splits and changed fields."""
    from lisai.config.models.training import DataSection
    from lisai.config.models.training.data import SplitRatios
    from lisai.data.data_loaders.split_manifest import collect_input_files, make_unprepared_split_manifest
    from lisai.training.quick_hdn import _check_noise_model
    from tifffile import TiffFile

    if not isinstance(settings, Settings):
        raise TypeError("A workspace Settings instance is required.")
    if not isinstance(request, QuickTrainingRequest):
        raise TypeError("request must be a QuickTrainingRequest.")
    snapshot = load_quick_training_snapshot(settings, request.snapshot_name)
    if len(snapshot.recording_paths) < 2:
        raise ValueError("Quick HDN requires at least two independent TIFF recordings; a timelapse is one file.")
    if request.split_seed is not None and (type(request.split_seed) is not int or request.split_seed < 0):
        raise ValueError("split_seed must be a nonnegative integer.")
    if type(request.restore_after_training) is not bool:
        raise TypeError("restore_after_training must be a boolean.")
    cfg, source_revision, authored_revision, source = _training_yaml_source(request, settings)
    changes: dict[str, dict[str, Any]] = {}
    experiment = _section(cfg, "experiment")
    task = experiment.get("task")
    task_name = task.get("name", "custom") if isinstance(task, dict) else task
    if task_name not in ("denoising_hdn", "custom", None):
        raise ValueError("Train & Restore currently supports unsupervised HDN/LVAE configurations only.")
    if isinstance(task, dict) and task.get("supervised", False):
        raise ValueError("A supervised HDN configuration cannot be used for quick training.")
    authored_data = _section(cfg, "data")
    if authored_data.get("paired", False) or authored_data.get("target") or authored_data.get("gt"):
        raise ValueError("Quick training requires unpaired, unsupervised data; remove target/GT settings.")
    if authored_data.get("downsampling") or authored_data.get("artificial_movement"):
        raise ValueError("Synthetic downsampling/movement is not supported for quick HDN restoration.")
    if authored_data.get("mltpl_noise") or authored_data.get("mltpl_snr_prm"):
        raise ValueError("Multi-SNR training is not supported for quick HDN restoration.")
    model = cfg.get("model") or {}
    if not isinstance(model, dict) or model.get("architecture") != "lvae":
        raise ValueError("Train & Restore currently requires an LVAE/HDN model configuration.")
    if not isinstance(cfg.get("saving") or {}, dict) or not cfg.get("saving", {}).get("enabled", True):
        raise ValueError("Train & Restore needs saving.enabled=true to retain a model checkpoint.")

    exp_name = _safe_experiment_name(request.experiment_name or experiment.get("exp_name") or "quick_hdn")
    _put(cfg, changes, "experiment.mode", "train")
    _put(cfg, changes, "experiment.exp_name", exp_name)
    _put(cfg, changes, "experiment.overwrite", False)
    # Restore is an explicit workflow operation; automatic benchmark evaluation
    # requires a real held-out test dataset which quick snapshots do not have.
    _put(cfg, changes, "experiment.post_training_inference", False)
    _put(cfg, changes, "routing.data_subfolder", "")
    _put(cfg, changes, "data.dataset_name", snapshot.name)
    _put(cfg, changes, "data.data_format", snapshot.data_format)
    _put(cfg, changes, "data.canonical_load", True)
    _put(cfg, changes, "data.input", _snapshot_input(snapshot))
    _put(cfg, changes, "data.target", None)
    _put(cfg, changes, "data.paired", False)
    _put(cfg, changes, "data.prep_before", False)
    _put(cfg, changes, "data.already_split", False)
    # Clear deprecated alias: the resolver otherwise can reintroduce stale paths.
    for alias in ("inp", "gt"):
        if alias in authored_data:
            _put(cfg, changes, f"data.{alias}", None)
    _put(cfg, changes, "data.filters", ["tif", "tiff"])
    if snapshot.data_format == "single" and authored_data.get("timelapse_prm"):
        raise ValueError("Source training config has timelapse parameters but snapshot has YX images.")
    split = deepcopy(authored_data.get("split_manifest") or {})
    if not isinstance(split, dict):
        raise ValueError("data.split_manifest must be a mapping.")
    if "ratios" not in split:
        split["ratios"] = {"train": 0.8, "val": 0.2, "test": 0.0}
    if request.split_ratios is not None:
        split["ratios"] = SplitRatios.model_validate(request.split_ratios).model_dump()
    if request.split_seed is not None:
        split["seed"] = request.split_seed
    _put(cfg, changes, "data.split_manifest", split)
    resolved = validate_training_yaml_text(yaml.safe_dump(cfg, sort_keys=False), settings)
    if resolved.data.paired or resolved.data.prep_before or resolved.data.already_split:
        raise ValueError("Resolved quick training data must be unpaired and unprepared.")
    if resolved.model is None or resolved.model.architecture != "lvae":
        raise ValueError("Resolved model is not LVAE.")
    if resolved.experiment.task.name == "denoising_hdn" and resolved.experiment.task.supervised:
        raise ValueError("Resolved HDN task is supervised.")
    if not resolved.saving.enabled:
        raise ValueError("Effective training must save its model checkpoint.")
    noise = resolved.noise_model
    noise_name = getattr(noise, "name", None) if not isinstance(noise, str) else noise
    if not noise_name:
        raise ValueError("Unsupervised HDN requires a calibrated noise model in the existing config.")
    _check_noise_model(Paths(settings), noise_name)

    file_data = DataSection.model_validate({
        **resolved.data.model_dump(exclude_none=True), "data_dir": snapshot.dataset_dir,
    })
    discovered = collect_input_files(file_data)
    if {p.resolve() for p in discovered} != {p.resolve() for p in snapshot.recording_paths}:
        raise ValueError("Snapshot files do not match the configured TIFF input filters.")
    preview = make_unprepared_split_manifest(file_data, data_format=snapshot.data_format)
    for source_file in snapshot.recording_paths:
        with TiffFile(source_file) as tif:
            shape = tuple(tif.series[0].shape)
        required_ndim = 2 if snapshot.data_format == "single" else 3
        if len(shape) != required_ndim:
            raise ValueError(f"{source_file.name}: expected {snapshot.data_format} image, got {shape}.")
        for key in ("patch_size", "val_patch_size"):
            size = getattr(resolved.data, key)
            if size and min(shape[-2:]) < size:
                raise ValueError(f"{source_file.name}: {key}={size} exceeds Y/X dimensions {shape[-2:]}.")

    snapshot_rev = _sha256(snapshot.manifest_path)
    cfg_exp = _section(cfg, "experiment")
    cfg_exp["quick_training"] = {
        "kind": _PROVENANCE_KIND,
        "snapshot_name": snapshot.name,
        "snapshot_manifest_sha256": snapshot_rev,
        "source_config": str(source) if source is not None else None,
        "source_ref": request.source_ref,
        "source_config_sha256": source_revision if source is not None else None,
        "authored_config_sha256": authored_revision,
        "restore_after_training": request.restore_after_training,
        "explicit_overrides": {
            **({"experiment_name": exp_name} if request.experiment_name is not None else {}),
            **({"split_seed": request.split_seed} if request.split_seed is not None else {}),
            **({"split_ratios": dict(request.split_ratios)} if request.split_ratios is not None else {}),
        },
        "data_changes": deepcopy(changes),
        "recordings": [p.name for p in snapshot.recording_paths],
    }
    target = _new_generated_path(settings, snapshot.name, exp_name)
    effective_revision = hashlib.sha256(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True).encode("utf-8")).hexdigest()
    advisory = noise_model_normalization_warning(cfg)
    warnings = ["Validation is based on separate recordings, not independent microscope specimens."]
    if advisory:
        warnings.append(advisory)
    return QuickTrainingPreflight(
        request=request, effective_config=cfg, effective_config_path=target,
        split_preview=preview, changes=changes,
        source_revision=source_revision, snapshot_revision=snapshot_rev,
        effective_revision=effective_revision,
        warnings=tuple(warnings),
        workspace_root=Path(settings.WORKSPACE_ROOT).resolve(),
        config_root=Path(settings.CONFIGS_ROOT).resolve(),
        authored_revision=authored_revision,
    )


def validate_quick_training_preflight(
    preflight: QuickTrainingPreflight, *, settings: Settings,
    config_text: str | None = None,
) -> str:
    """Revalidate a reviewed quick setup and return its frozen YAML content.

    Used by both the file-backed generated-config API and the shared
    submission path; it must not create files or launch a process.
    """
    if not isinstance(preflight, QuickTrainingPreflight):
        raise TypeError("preflight must be a QuickTrainingPreflight.")
    if (preflight.workspace_root != Path(settings.WORKSPACE_ROOT).resolve()
            or preflight.config_root != Path(settings.CONFIGS_ROOT).resolve()):
        raise ValueError("Quick training preflight belongs to another workspace; preview again.")
    request = preflight.request
    if request.source_config is not None:
        source = managed_training_config_path(settings, request.source_config)
        if not source.is_file() or _sha256(source) != preflight.source_revision:
            raise RuntimeError("Source training YAML changed since preview; preview again.")
    text = config_text if config_text is not None else request.config_text
    if text is not None:
        if hashlib.sha256(text.encode("utf-8")).hexdigest() != preflight.authored_revision:
            raise RuntimeError("Working training configuration changed since preview; preview again.")
    elif request.source_config is None:
        raise RuntimeError("Quick training source text is missing; preview again.")
    snapshot = load_quick_training_snapshot(settings, preflight.request.snapshot_name)
    if _sha256(snapshot.manifest_path) != preflight.snapshot_revision:
        raise RuntimeError("Quick snapshot changed since preview; preview again.")
    target = managed_training_config_path(settings, preflight.effective_config_path)
    if not target.relative_to(Path(settings.TRAINING_CONFIG_DIR).resolve()).parts[:1] == (_GENERATED,):
        raise ValueError("Generated configuration must be stored in the reserved _quick namespace.")
    # Revalidate before publishing, including the normalized runner input schema.
    payload = yaml.safe_dump(preflight.effective_config, sort_keys=False, allow_unicode=True)
    if hashlib.sha256(payload.encode("utf-8")).hexdigest() != preflight.effective_revision:
        raise RuntimeError("Effective config was modified since preview; preview again.")
    validate_training_yaml_text(payload, settings)
    return payload


def commit_quick_training(
    preflight: QuickTrainingPreflight, *, settings: Settings,
) -> SavedTrainingPlan:
    """Compatibility API: write an old-style _quick config for explicit callers."""
    from .config_editor import save_training_yaml_text

    payload = validate_quick_training_preflight(preflight, settings=settings)
    target = managed_training_config_path(settings, preflight.effective_config_path)
    save_training_yaml_text(payload, target, settings=settings, overwrite=False)
    return plan_for_training_config(target, settings=settings)


def plan_restore_from_run(
    *, settings: Settings, run_id: str, snapshot_name: str, checkpoint: str = "best",
) -> RestorePlan:
    """Require an exact, completed, checkpoint-bearing run trained on this snapshot."""
    if checkpoint not in {"best", "last"}:
        raise ValueError("checkpoint must be 'best' or 'last'.")
    snapshot = load_quick_training_snapshot(settings, snapshot_name)
    from lisai.runs.lookup import resolve_run_ref
    from .catalogs import list_usable_training_runs

    reference = RunRef(run_id)
    run = resolve_run_ref(reference, paths=Paths(settings))
    if run.metadata.status != "completed" or run.dataset != snapshot.name:
        raise ValueError("The selected run is not a completed training run for this snapshot.")
    candidates = [r for r in list_usable_training_runs(settings) if r["run_id"] == reference.run_id]
    if len(candidates) != 1 or not candidates[0]["checkpoints"].get(checkpoint):
        raise FileNotFoundError(f"Completed run {reference.run_id} has no available {checkpoint} checkpoint.")
    config_path = Paths(settings).cfg_train_path(run_dir=run.run_dir)
    if not config_path.is_file():
        raise FileNotFoundError(f"The training run has no saved configuration: {config_path}")
    try:
        cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError("The saved run configuration is not valid YAML.") from exc
    info = (cfg.get("experiment") or {}).get("quick_training") if isinstance(cfg, dict) else None
    if (not isinstance(info, dict) or info.get("kind") != _PROVENANCE_KIND
            or info.get("snapshot_name") != snapshot.name):
        raise ValueError("The selected run does not record matching quick-training provenance.")
    if info.get("snapshot_manifest_sha256") != _sha256(snapshot.manifest_path):
        raise ValueError("The quick snapshot manifest differs from the one used for this run.")
    output_dir = run.run_dir / "restored" / checkpoint
    return RestorePlan(
        run_id=reference.run_id, run_dir=run.run_dir, snapshot=snapshot,
        checkpoint=checkpoint, output_dir=output_dir,
        manifest_path=run.run_dir / f"restore_{checkpoint}_manifest.json",
    )


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", prefix=f".{path.name}.", suffix=".tmp",
            dir=path.parent, delete=False,
        ) as handle:
            temp_path = Path(handle.name)
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
        os.replace(temp_path, path)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def _load_quick_snapshot_for_prediction(source: Path, data_format: str):
    """Interpret QYX/IYX as time *only* for an explicitly typed quick snapshot.

    The generic file-opening API remains strict: it cannot assume Q means
    time. A quick snapshot, by contrast, was created with an explicit TYX
    selection and validated TIFF headers, so its axes are unambiguous here.
    """
    import numpy as np
    from tifffile import TiffFile
    from lisai.application.inference_io import TiffInputInfo

    expected = "YX" if data_format == "single" else "TYX"
    accepted = {expected} | ({"QYX", "IYX"} if data_format == "timelapse" else set())
    with TiffFile(source) as tif:
        if len(tif.series) != 1:
            raise ValueError(f"{source.name}: expected exactly one image series.")
        axes = str(tif.series[0].axes).upper()
        if axes not in accepted:
            raise ValueError(f"{source.name}: axes {axes!r} incompatible with snapshot format {data_format!r}.")
        data = np.asarray(tif.series[0].asarray())
    if data.ndim != len(expected) or any(dim < 1 for dim in data.shape) or data.dtype.kind not in "uif":
        raise ValueError(f"{source.name}: invalid grayscale image {data.shape}, {data.dtype}.")
    return data, TiffInputInfo(source, expected, tuple(data.shape), str(data.dtype))


def restore_quick_training(
    plan: RestorePlan, *, settings: Settings,
    retry_failed: bool = True,
) -> RestoreResult:
    """Predict one snapshot TIFF at a time; record partial failures and safe retries.

    A successful saved output is reused when its recorded SHA-256 still matches.
    Failures never change the training run's completed status.
    """
    if not isinstance(plan, RestorePlan):
        raise TypeError("plan must be a RestorePlan.")
    # Revalidate run/checkpoint and snapshot integrity before a new restore.
    current = plan_restore_from_run(
        settings=settings, run_id=plan.run_id,
        snapshot_name=plan.snapshot.name, checkpoint=plan.checkpoint,
    )
    if (current.run_dir.resolve() != plan.run_dir.resolve()
            or current.output_dir.resolve() != plan.output_dir.resolve()
            or current.manifest_path.resolve() != plan.manifest_path.resolve()):
        raise ValueError("Restore plan belongs to another workspace, run or output destination.")
    plan = current
    from lisai.api import predict
    from lisai.application.inference_io import (
        InferenceProvenance, save_prediction_tiff,
    )
    from lisai.config.models.inference import ApplyOverrides, CheckpointOverrides

    overrides = ApplyOverrides(checkpoint=CheckpointOverrides(best_or_last=plan.checkpoint))
    entries: dict[str, Any] = {}
    if plan.manifest_path.exists():
        try:
            prior = json.loads(plan.manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Damaged restore manifest: {plan.manifest_path}") from exc
        if (prior.get("kind") != "lisai_quick_restore" or prior.get("run_id") != plan.run_id
                or prior.get("checkpoint") != plan.checkpoint or prior.get("snapshot") != plan.snapshot.name):
            raise ValueError("Existing restore manifest belongs to another run/snapshot/checkpoint.")
        entries = prior.get("recordings", {})
        if not isinstance(entries, dict):
            raise ValueError("Malformed restore manifest recordings.")

    def persist() -> None:
        _write_json_atomic(plan.manifest_path, {
            "version": 1, "kind": "lisai_quick_restore",
            "run_id": plan.run_id, "checkpoint": plan.checkpoint,
            "snapshot": plan.snapshot.name,
            "snapshot_manifest_sha256": _sha256(plan.snapshot.manifest_path),
            "recordings": entries,
        })

    completed: list[Path] = []
    skipped: list[Path] = []
    failures: dict[str, str] = {}
    for source in plan.snapshot.recording_paths:
        name = source.name
        output = plan.output_dir / f"{source.name}.restored.tif"
        previous = entries.get(name, {})
        if (previous.get("status") == "completed"
                and previous.get("output") == output.name
                and output.is_file() and previous.get("output_sha256") == _sha256(output)):
            skipped.append(output)
            continue
        if previous.get("status") == "failed" and not retry_failed:
            failures[name] = str(previous.get("error", "Previous prediction failed"))
            continue
        if output.exists():
            # Never overwrite an output that the manifest cannot authenticate.
            failures[name] = f"Output already exists but is not a verified prior prediction: {output}"
            entries[name] = {"status": "failed", "error": failures[name], "output": output.name}
            persist()
            continue
        try:
            data, metadata = _load_quick_snapshot_for_prediction(source, plan.snapshot.data_format)
            prediction, info = predict(
                RunRef(plan.run_id), data, settings=settings,
                overrides=overrides, return_info=True,
            )
            save_prediction_tiff(
                output, prediction, axes=metadata.axes, info=info,
                provenance=InferenceProvenance(
                    source_path=source, model=RunRef(plan.run_id), overrides=overrides,
                ),
            )
            entries[name] = {
                "status": "completed", "source": name,
                "output": output.name, "output_sha256": _sha256(output),
                "source_frame_indices": list(info.source_frame_indices),
                "black_output_indices": list(info.black_output_indices),
            }
            completed.append(output)
        except Exception as exc:
            failures[name] = f"{type(exc).__name__}: {exc}"
            entries[name] = {"status": "failed", "source": name,
                             "output": output.name, "error": failures[name]}
        persist()
    return RestoreResult(plan, tuple(completed), tuple(skipped), failures)


__all__ = [
    "QuickTrainingRequest", "QuickTrainingPreflight", "RestorePlan", "RestoreResult",
    "preview_quick_training", "commit_quick_training", "plan_restore_from_run",
    "restore_quick_training",
]
