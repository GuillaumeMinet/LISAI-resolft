"""Inspect actual preprocessed representations and bind them to a training YAML.

Registry membership alone never means a dataset is prepared. Readiness is
per output. A matching modern preprocessing manifest provides verification;
legacy datasets without that manifest may be ready after read-only inspection.
The existing TrainingConfigDocument remains the only YAML editor.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from enum import Enum
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any

import yaml

from lisai.data.dataset_registry import (
    load_dataset_registry, registry_data_format_for_output,
    registry_value_for_data_type,
)
from lisai.infra.paths import Paths

if TYPE_CHECKING:
    from lisai.config.settings import Settings
    from .config_document import TrainingConfigDocument


class PreparedReadiness(str, Enum):
    VERIFIED = "verified"
    READY_LEGACY = "ready_legacy"
    INCOMPLETE = "incomplete"

    @property
    def label(self) -> str:
        return {
            self.VERIFIED: "Verified",
            self.READY_LEGACY: "Ready — legacy",
            self.INCOMPLETE: "Incomplete",
        }[self]


@dataclass(frozen=True)
class PreparedInputOption:
    dataset_name: str
    data_type: str
    output_key: str
    output_path: str
    role: str
    axes: str
    data_format: str
    preprocess_root: Path
    train_count: int
    val_count: int
    test_count: int
    ready_for_training: bool
    warnings: tuple[str, ...]
    split_mode: str | None = None
    verified_manifest: bool = False
    readiness: PreparedReadiness = PreparedReadiness.INCOMPLETE


@dataclass(frozen=True)
class PreparedDatasetChangePreview:
    dataset_name: str
    data_type: str
    input_key: str
    target_key: str | None
    changes: tuple[tuple[tuple[str, ...], Any, Any], ...]
    warnings: tuple[str, ...]
    document_revision: str
    prepared_revision: str


def _relative_output_path(value: Any) -> str:
    if not isinstance(value, str) or "\\" in value:
        raise ValueError(f"Invalid prepared output path {value!r}.")
    if not value:
        return ""
    path = PurePosixPath(value)
    if (path.is_absolute() or any(part in {".", ".."} for part in value.split("/"))
            or "//" in value or ":" in value):
        raise ValueError(f"Unsafe prepared output path {value!r}.")
    return path.as_posix()


def _files(folder: Path) -> tuple[Path, ...]:
    if not folder.is_dir():
        return ()
    return tuple(sorted(
        (p for p in folder.iterdir() if p.is_file() and not p.is_symlink()
         and p.suffix.lower() in {".tif", ".tiff"}),
        key=lambda p: p.name,
    ))


def _manifest(paths: Paths, dataset_name: str, data_type: str) -> dict | None:
    log_path = paths.preprocess_log_path(
        dataset_name=dataset_name, data_type=data_type, usage="training"
    )
    if not log_path.is_file():
        return None
    try:
        body = yaml.safe_load(log_path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return {"status": "invalid"}
    if not isinstance(body, dict):
        return {"status": "invalid"}
    return body


def _manifest_output_verified(
    manifest: dict, *, dataset_name: str, data_type: str, output_key: str,
    preprocess_root: Path, output_path: str,
) -> bool:
    if (manifest.get("status") != "success"
            or manifest.get("dataset_name") != dataset_name
            or manifest.get("data_type") != data_type
            or manifest.get("usage") != "training"):
        return False
    items = manifest.get("items")
    if not isinstance(items, list) or not items:
        return False
    observed: dict[str, set[Path]] = {"train": set(), "val": set(), "test": set()}
    for item in items:
        if not isinstance(item, dict) or item.get("split") not in {"train", "val", "test"}:
            return False
        saved = item.get("saved_outputs")
        if not isinstance(saved, dict) or output_key not in saved:
            return False
        try:
            relative = _relative_output_path(saved[output_key])
        except ValueError:
            return False
        output_file = (preprocess_root / relative).resolve()
        split_name = item["split"]
        expected_parent = (preprocess_root / output_path / split_name).resolve()
        if (not output_file.is_relative_to(preprocess_root)
                or output_file.parent != expected_parent or not output_file.is_file()):
            return False
        # A file may exist but be an empty or invalid TIFF after an interrupted
        # write. Validate its header without decoding all microscopy pixels.
        try:
            import tifffile
            with tifffile.TiffFile(output_file) as image:
                if len(image.series) != 1 or not image.series[0].shape:
                    return False
        except (OSError, ValueError, KeyError, RuntimeError):
            return False
        observed[split_name].add(output_file)
    return all(observed[split] == set(_files(preprocess_root / output_path / split))
               for split in ("train", "val", "test"))


def _legacy_output_declarations(info: dict, kind: str) -> list[dict[str, str]]:
    """Resolve older registry structure/defaults without changing the registry.

    Older LISAI registries often had `structure` and `defaults`, but not the
    per-output declarations introduced with the newer preprocessing engine.
    Infer roles only from explicit default input/target references.
    """
    defaults = registry_value_for_data_type(info, "defaults", kind)
    defaults = defaults if isinstance(defaults, dict) else {}
    raw = registry_value_for_data_type(info, "outputs", kind)
    if not isinstance(raw, list) or not raw:
        raw = registry_value_for_data_type(info, "structure", kind)
    if not isinstance(raw, list):
        return []
    declarations: list[dict[str, str]] = []
    for value in raw:
        if isinstance(value, dict):
            output = dict(value)
            key = str(output.get("key", output.get("path", "")))
            path = str(output.get("path", key))
        elif isinstance(value, str):
            path = value
            key = value or "main"
            output = {"key": key, "path": path}
        else:
            continue
        # Explicit modern roles win. Older declarations need unambiguous
        # defaults to say which stream is input or ground truth.
        if not output.get("role"):
            if path == defaults.get("input"):
                output["role"] = "inp"
            elif path == defaults.get("target"):
                output["role"] = "gt"
            else:
                output["role"] = "aux"
        output["key"] = key
        output["path"] = path
        declarations.append(output)
    return declarations


def _inspect_tiff_headers(
    files: tuple[Path, ...], *, data_format: str, axes: str, role: str,
) -> list[str]:
    """Read only TIFF headers, not microscopy image pixel arrays."""
    import tifffile
    problems: list[str] = []
    expected_axes = {"YX": 2, "TYX": 3}
    dims = expected_axes.get(axes) or {"single": 2, "timelapse": 3, "mltpl_snr": 3}.get(data_format)
    for file in files:
        try:
            with tifffile.TiffFile(file) as tif:
                if len(tif.series) != 1:
                    raise ValueError("expected one TIFF series")
                series = tif.series[0]
                shape = series.shape
                if not shape or any(int(size) <= 0 for size in shape):
                    raise ValueError("empty image dimensions")
                if dims is not None and len(shape) != dims:
                    # Multiple-SNR targets can be single-frame GT images.
                    if not (role == "gt" and data_format == "mltpl_snr" and len(shape) == 2):
                        raise ValueError(f"expected {dims}D, found shape {shape}")
                metadata_axes = str(series.axes)
                if any(axis in metadata_axes for axis in "ZC"):
                    # Explicit Z stacks or multichannel images are not YX/TYX
                    # training recordings. Unknown tifffile Q/I/S frame axes
                    # remain compatible with historical unlabeled stacks.
                    raise ValueError(f"unsupported TIFF axes {metadata_axes!r}")
        except Exception as exc:
            problems.append(f"Unreadable or incompatible TIFF {file.name!r}: {exc}")
            if len(problems) >= 3:
                problems.append("Additional TIFF errors omitted.")
                break
    return problems


def _inspect_stream(root: Path, subdir: str, *, fmt: str, axes: str, role: str):
    """Inspect a registered output and its split folders, without modifying it."""
    issues: list[str] = []
    target = root / subdir
    if not target.resolve().is_relative_to(root.resolve()) or target.resolve() != (
        root.resolve() / subdir
    ):
        return {split: () for split in ("train", "val", "test")}, [
            "Prepared output path escapes its dataset or uses a symlink."]
    inventory = {}
    for split in ("train", "val", "test"):
        folder = target / split
        if folder.is_symlink():
            issues.append(f"Unsafe symlink for {split} split folder.")
            inventory[split] = ()
            continue
        if not folder.is_dir():
            if split in {"train", "val"}:
                issues.append("No validation TIFFs: validation folder is missing." if split == "val"
                              else "Missing train folder in prepared output.")
            inventory[split] = ()
            continue
        if any(file.is_symlink() and file.suffix.lower() in {".tif", ".tiff"}
               for file in folder.iterdir()):
            issues.append(f"Unsafe symlink TIFF in {split} split.")
        inventory[split] = _files(folder)
        if split in {"train", "val"} and not inventory[split]:
            issues.append("No validation TIFFs in prepared output." if split == "val"
                          else "No train TIFFs in prepared output.")
        issues.extend(f"{split}: {problem}" for problem in _inspect_tiff_headers(
            inventory[split], data_format=fmt, axes=axes, role=role))
    return inventory, issues


def _legacy_log_eligible(manifest: dict | None) -> bool:
    if manifest is None:
        return True
    # Explicitly failed, interrupted or invalid modern logs must never be
    # reinterpreted as legacy just because files are still present.
    if any(key in manifest for key in ("status", "items", "version", "dataset_name",
                                      "data_type", "usage", "pipeline", "config")):
        return False
    return True


def list_prepared_inputs(
    settings: Settings, dataset_name: str, *, data_type: str | None = None,
) -> tuple[PreparedInputOption, ...]:
    """Inspect declared prepared streams, distinguishing verified and legacy-ready."""
    from .quick_snapshots import _safe_component
    _safe_component(dataset_name, label="dataset name")
    paths = Paths(settings)
    info = load_dataset_registry(paths.dataset_registry_path()).get(dataset_name)
    if info is None:
        raise ValueError(f"Dataset {dataset_name!r} is not registered.")
    if info.get("usage", "training") != "training" or info.get("for_training", True) is False:
        return ()

    outputs_by_type = info.get("outputs", {})
    structure_by_type = info.get("structure", {})
    defaults_by_type = info.get("defaults", {})
    kinds = set()
    for section in (outputs_by_type, structure_by_type, defaults_by_type):
        if isinstance(section, dict):
            kinds.update(section)
    results: list[PreparedInputOption] = []
    for kind in sorted(kinds):
        if data_type is not None and data_type != kind:
            continue
        try:
            _safe_component(kind, label="data type")
        except ValueError:
            continue
        outputs = _legacy_output_declarations(info, kind)
        if not outputs:
            continue
        dataset_root = paths.dataset_dir(dataset_name=dataset_name, usage="training").resolve()
        root = paths.dataset_preprocess_dir(dataset_name=dataset_name, data_type=kind, usage="training").resolve()
        if not root.is_relative_to(dataset_root):
            continue
        manifest = _manifest(paths, dataset_name, kind)
        for output in outputs:
            key = str(output.get("key", ""))
            try:
                _safe_component(key, label="prepared output key")
                subdir = _relative_output_path(output.get("path", key))
            except ValueError:
                continue
            role = str(output.get("role", ""))
            axes = str(output.get("axes", ""))
            fmt = output.get("data_format_override") or registry_data_format_for_output(info, kind, key)
            fmt = str(fmt) if fmt is not None else ""
            inventory, errors = _inspect_stream(root, subdir, fmt=fmt, axes=axes, role=role)
            train, val, test = (inventory[split] for split in ("train", "val", "test"))
            warnings: list[str] = list(errors)
            if role not in {"inp", "gt"}:
                warnings.append("Auxiliary output is not a training input or target (check registry defaults/roles).")
            if fmt not in {"single", "timelapse", "mltpl_snr"}:
                warnings.append(f"Unknown loader data format {fmt!r}.")
            if not test:
                warnings.append("No independent test split in this representation.")
            verified = bool(manifest is not None and _manifest_output_verified(
                manifest, dataset_name=dataset_name, data_type=kind,
                output_key=key, preprocess_root=root, output_path=subdir,
            ))
            if manifest is None:
                warnings.append("No preprocessing log: legacy output is unverified.")
            elif _legacy_log_eligible(manifest):
                warnings.append("Older preprocessing log format: legacy output is unverified.")
            elif manifest.get("status") != "success":
                warnings.append(f"Preprocessing log status: {manifest.get('status', 'invalid')}.")
            elif not verified:
                warnings.append("Preprocessing manifest or output files are incomplete/inconsistent.")
            eligible_layout = not errors and bool(train and val) and role in {"inp", "gt"} and fmt in {
                "single", "timelapse", "mltpl_snr"}
            if eligible_layout and verified:
                readiness = PreparedReadiness.VERIFIED
            elif eligible_layout and _legacy_log_eligible(manifest):
                readiness = PreparedReadiness.READY_LEGACY
            else:
                readiness = PreparedReadiness.INCOMPLETE
            split_mode = None
            if manifest is not None:
                cfg = manifest.get("config", {})
                split_info = cfg.get("split", {}) if isinstance(cfg, dict) else {}
                if isinstance(split_info, dict) and split_info.get("enabled"):
                    split_mode = str(split_info.get("mode", "random"))
            results.append(PreparedInputOption(
                dataset_name, kind, key, subdir, role, axes, fmt, root,
                len(train), len(val), len(test), readiness != PreparedReadiness.INCOMPLETE,
                tuple(warnings), split_mode, verified, readiness,
            ))
    return tuple(results)


def _prepared_token(settings, dataset_name: str, data_type: str) -> str:
    """Revision of registry, preprocess log and on-disk split inventory."""
    paths = Paths(settings)
    root = paths.dataset_preprocess_dir(dataset_name=dataset_name, data_type=data_type, usage="training")
    digest = hashlib.sha256()
    for file in (paths.dataset_registry_path(),
                 paths.preprocess_log_path(dataset_name=dataset_name, data_type=data_type)):
        if file.exists():
            digest.update(file.read_bytes())
    if root.exists():
        for file in sorted(p for p in root.rglob("*") if p.is_file()):
            stat = file.stat()
            digest.update(f"{file.relative_to(root)}:{stat.st_size}:{stat.st_mtime_ns}\n".encode())
    return digest.hexdigest()


def _get_option(settings, dataset_name: str, data_type: str, key: str) -> PreparedInputOption:
    options = [opt for opt in list_prepared_inputs(settings, dataset_name, data_type=data_type)
               if opt.output_key == key]
    if len(options) != 1:
        raise ValueError(f"Choose an explicit, unique prepared output key; {key!r} is not unambiguous.")
    return options[0]


def _validate_pairing(input_opt: PreparedInputOption, target_opt: PreparedInputOption) -> None:
    """The paired loader matches files by name, not by inventory counts alone."""
    for split in ("train", "val", "test"):
        inp = {p.name for p in _files(input_opt.preprocess_root / input_opt.output_path / split)}
        gt = {p.name for p in _files(target_opt.preprocess_root / target_opt.output_path / split)}
        if inp != gt:
            missing_gt = sorted(inp - gt)
            missing_input = sorted(gt - inp)
            raise ValueError(
                f"Paired input/target {split} filenames differ "
                f"(missing GT: {missing_gt[:3]}; missing input: {missing_input[:3]})."
            )


def preview_prepared_dataset_change(
    document: TrainingConfigDocument, settings: Settings, dataset_name: str,
    *, data_type: str, input_key: str, target_key: str | None = None,
) -> PreparedDatasetChangePreview:
    """Return exact proposed YAML changes; do not edit the document."""
    original = document.yaml_text
    try:
        cfg = yaml.safe_load(original)
    except yaml.YAMLError as exc:
        raise ValueError("Training YAML cannot be parsed.") from exc
    if not isinstance(cfg, dict) or not isinstance(cfg.get("data"), dict):
        raise ValueError("Training YAML must contain a data mapping.")
    inp = _get_option(settings, dataset_name, data_type, input_key)
    if inp.role != "inp" or not inp.ready_for_training:
        raise ValueError(f"Prepared input {input_key!r} is not training ready: {'; '.join(inp.warnings)}")
    target = _get_option(settings, dataset_name, data_type, target_key) if target_key is not None else None
    if target is not None and (target.role != "gt" or not target.ready_for_training):
        raise ValueError(f"Prepared target {target_key!r} is not training ready: {'; '.join(target.warnings)}")
    if target is not None and (target.train_count != inp.train_count or target.val_count != inp.val_count):
        raise ValueError("Paired input/target split counts are different.")
    if target is not None and target_key == input_key:
        raise ValueError("Input and target must be different prepared outputs.")
    if target is not None:
        _validate_pairing(inp, target)
    old_data = cfg["data"]
    old_paired = bool(old_data.get("paired", False))
    task = cfg.get("experiment", {}).get("task", {})
    task_name = str(task.get("name", "")) if isinstance(task, dict) else ""
    # CARE / UNet-RCAN are paired tasks even without a `supervised` field.
    supervised = (bool(task.get("supervised", False)) if task_name == "denoising_hdn"
                  else task_name in {"denoising_care", "denoising_unetrcan"} or old_paired)
    if supervised and target is None:
        raise ValueError("Supervised training requires an explicit prepared target selection.")
    if not supervised and target is not None:
        raise ValueError("Cannot add a supervised target to the current unsupervised task.")
    if old_paired and target is None:
        raise ValueError("Current training configuration expects paired inputs; select a target.")
    paths = Paths(settings)
    relative_root = inp.preprocess_root.relative_to(
        paths.dataset_dir(dataset_name=dataset_name, usage="training").resolve()
    ).as_posix()
    desired = {
        ("routing", "data_subfolder"): relative_root,
        ("data", "dataset_name"): dataset_name,
        ("data", "input"): inp.output_path,
        ("data", "target"): target.output_path if target is not None else None,
        ("data", "data_format"): inp.data_format,
        ("data", "prep_before"): True,
        ("data", "already_split"): True,
        ("data", "paired"): bool(target),
    }
    changes = tuple((path, document.read_field(path), new)
                    for path, new in desired.items() if document.read_field(path) != new)
    warnings = tuple(dict.fromkeys((*inp.warnings, *(target.warnings if target else ()))))
    return PreparedDatasetChangePreview(
        dataset_name, data_type, input_key, target_key, changes, warnings,
        hashlib.sha256(original.encode("utf-8")).hexdigest(),
        _prepared_token(settings, dataset_name, data_type),
    )


def apply_prepared_dataset_change(
    document: TrainingConfigDocument, preview: PreparedDatasetChangePreview,
    *, settings: Settings,
) -> None:
    """Apply a reviewed preview atomically to the existing YAML text buffer."""
    from .schema_editor import update_yaml_field

    if hashlib.sha256(document.yaml_text.encode("utf-8")).hexdigest() != preview.document_revision:
        raise RuntimeError("Training configuration changed since preview. Review it again.")
    if _prepared_token(settings, preview.dataset_name, preview.data_type) != preview.prepared_revision:
        raise RuntimeError("Prepared dataset changed since preview. Inspect the data again.")
    # Check readiness again in case the files disappeared after revision inspection.
    if not _get_option(settings, preview.dataset_name, preview.data_type, preview.input_key).ready_for_training:
        raise RuntimeError("Prepared input is no longer training ready.")
    if preview.target_key is not None:
        target_now = _get_option(settings, preview.dataset_name, preview.data_type, preview.target_key)
        if not target_now.ready_for_training:
            raise RuntimeError("Prepared target is no longer training ready.")
        _validate_pairing(
            _get_option(settings, preview.dataset_name, preview.data_type, preview.input_key),
            target_now,
        )
    text = document.yaml_text
    for path, _old, new in preview.changes:
        text = update_yaml_field(text, path, new)
    document.replace_text(text)


@dataclass(frozen=True)
class PreparedTrainingSelection:
    """Explicit, immutable selection of managed prepared inputs for one session.

    A selection is a value, never a mutation of a reusable training YAML.
    ``revision`` detects later changes to the registry, manifest or files.
    """
    dataset_name: str
    data_type: str
    input_key: str
    target_key: str | None
    data_subfolder: str
    input: str
    target: str | None
    data_format: str
    readiness: PreparedReadiness
    warnings: tuple[str, ...]
    revision: str

    def training_fields(self) -> dict[str, dict[str, Any]]:
        """Overlay for future effective training YAML (UX-5), not applied here."""
        return {
            "routing": {"data_subfolder": self.data_subfolder},
            "data": {
                "dataset_name": self.dataset_name,
                "input": self.input,
                "target": self.target,
                "data_format": self.data_format,
                "prep_before": True,
                "already_split": True,
                "paired": self.target_key is not None,
            },
        }


def select_prepared_training_data(
    settings: Settings, dataset_name: str, *,
    data_type: str, input_key: str, target_key: str | None = None,
) -> PreparedTrainingSelection:
    """Validate an input/GT pair without a configuration document or writes."""
    inp = _get_option(settings, dataset_name, data_type, input_key)
    if inp.role != "inp" or not inp.ready_for_training:
        raise ValueError(f"Input {input_key!r} is not ready: {'; '.join(inp.warnings)}")
    target = None
    if target_key is not None:
        if target_key == input_key:
            raise ValueError("Input and target must be different prepared outputs.")
        target = _get_option(settings, dataset_name, data_type, target_key)
        if target.role != "gt" or not target.ready_for_training:
            raise ValueError(f"Target {target_key!r} is not ready: {'; '.join(target.warnings)}")
        if target.preprocess_root != inp.preprocess_root or target.data_format != inp.data_format:
            raise ValueError("Input and target must use the same preprocessing root and data format.")
        _validate_pairing(inp, target)
    paths = Paths(settings)
    dataset_dir = paths.dataset_dir(dataset_name=dataset_name, usage="training").resolve()
    relative = inp.preprocess_root.relative_to(dataset_dir).as_posix()
    warnings = tuple(dict.fromkeys((*inp.warnings, *(target.warnings if target else ()))))
    readiness = (PreparedReadiness.VERIFIED if inp.verified_manifest and
                 (target is None or target.verified_manifest) else PreparedReadiness.READY_LEGACY)
    return PreparedTrainingSelection(
        dataset_name, data_type, input_key, target_key, relative,
        inp.output_path, target.output_path if target else None,
        inp.data_format, readiness, warnings,
        _prepared_token(settings, dataset_name, data_type),
    )


def validate_prepared_training_selection(
    selection: PreparedTrainingSelection, *, settings: Settings,
) -> PreparedTrainingSelection:
    """Reject stale or no-longer-ready selections before future submission."""
    if selection.revision != _prepared_token(settings, selection.dataset_name, selection.data_type):
        raise RuntimeError("Prepared dataset changed since selection; inspect and choose again.")
    current = select_prepared_training_data(
        settings, selection.dataset_name, data_type=selection.data_type,
        input_key=selection.input_key, target_key=selection.target_key,
    )
    if current != selection:
        raise RuntimeError("Prepared data selection changed; review it before training.")
    return current


__all__ = [
    "PreparedInputOption", "PreparedReadiness", "PreparedDatasetChangePreview",
    "PreparedTrainingSelection", "list_prepared_inputs",
    "preview_prepared_dataset_change", "apply_prepared_dataset_change",
    "select_prepared_training_data", "validate_prepared_training_selection",
]
