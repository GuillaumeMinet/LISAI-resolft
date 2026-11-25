"""Discover preprocessed outputs from their train/val folders.

The registry locates and describes outputs; preprocessing manifests are not
readiness gates. Actual TIFF compatibility is validated by the training loader.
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
    PREPROCESSED = "preprocessed"
    NOT_PREPROCESSED = "not_preprocessed"

    @property
    def label(self) -> str:
        return {
            self.PREPROCESSED: "Preprocessed",
            self.NOT_PREPROCESSED: "Not preprocessed",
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
    readiness: PreparedReadiness = PreparedReadiness.NOT_PREPROCESSED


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


def _output_declarations(info: dict, kind: str) -> list[dict[str, str]]:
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


def _inspect_stream(root: Path, subdir: str):
    """Count TIFFs in prepared splits without opening images or reading logs.

    Directory and symlink checks prevent escaping the selected dataset. Image
    contents, axes and paired compatibility belong to training preflight.
    """
    target = root / subdir
    if (not target.resolve().is_relative_to(root.resolve())
            or target.resolve() != root.resolve() / subdir):
        return {split: () for split in ("train", "val", "test")}, [
            "Prepared output path escapes its dataset or uses a symlink."]
    issues: list[str] = []
    inventory = {}
    for split in ("train", "val", "test"):
        folder = target / split
        if folder.is_symlink():
            inventory[split] = ()
            if split in {"train", "val"}:
                issues.append(f"Unsafe symlink for {split} split folder.")
            continue
        files = _files(folder)
        if split in {"train", "val"} and folder.is_dir() and any(
            file.is_symlink() and file.suffix.lower() in {".tif", ".tiff"}
            for file in folder.iterdir()
        ):
            issues.append(f"Unsafe symlink TIFF in {split} split.")
        inventory[split] = files
        if split in {"train", "val"} and not files:
            issues.append("No validation TIFFs in prepared output." if split == "val"
                          else "No train TIFFs in prepared output.")
    return inventory, issues


def list_prepared_inputs(
    settings: Settings, dataset_name: str, *, data_type: str | None = None,
) -> tuple[PreparedInputOption, ...]:
    """Report which registered outputs have populated train/val TIFF folders."""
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
        outputs = _output_declarations(info, kind)
        if not outputs:
            continue
        dataset_root = paths.dataset_dir(dataset_name=dataset_name, usage="training").resolve()
        root = paths.dataset_preprocess_dir(dataset_name=dataset_name, data_type=kind, usage="training").resolve()
        if not root.is_relative_to(dataset_root):
            continue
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
            inventory, errors = _inspect_stream(root, subdir)
            train, val, test = (inventory[split] for split in ("train", "val", "test"))
            warnings: list[str] = list(errors)
            if role not in {"inp", "gt"}:
                warnings.append("Auxiliary output is not a training input or target (check registry defaults/roles).")
            if fmt not in {"single", "timelapse", "mltpl_snr"}:
                warnings.append(f"Unknown loader data format {fmt!r}.")
            preprocessed = bool(train and val) and not errors
            readiness = (PreparedReadiness.PREPROCESSED if preprocessed
                         else PreparedReadiness.NOT_PREPROCESSED)
            # The status only describes physical preparation; whether a stream
            # can be selected as input/GT also depends on registry metadata.
            selectable = (preprocessed and role in {"inp", "gt"}
                          and fmt in {"single", "timelapse", "mltpl_snr"})
            split_metadata = registry_value_for_data_type(info, "split", kind)
            split_mode = (str(split_metadata.get("mode"))
                          if isinstance(split_metadata, dict) and split_metadata.get("enabled")
                          and split_metadata.get("mode") else None)
            results.append(PreparedInputOption(
                dataset_name, kind, key, subdir, role, axes, fmt, root,
                len(train), len(val), len(test), selectable,
                tuple(warnings), split_mode, readiness,
            ))
    return tuple(results)


def _prepared_token(settings, dataset_name: str, data_type: str) -> str:
    """Revision of the registry and on-disk TIFF inventory (not preprocess logs)."""
    paths = Paths(settings)
    root = paths.dataset_preprocess_dir(dataset_name=dataset_name, data_type=data_type, usage="training")
    digest = hashlib.sha256()
    registry = paths.dataset_registry_path()
    if registry.exists():
        digest.update(registry.read_bytes())
    if root.exists():
        for file in sorted(p for p in root.rglob("*") if p.is_file()
                           and p.suffix.lower() in {".tif", ".tiff"}):
            stat = file.stat()
            digest.update(f"{file.relative_to(root)}:{stat.st_size}:{stat.st_mtime_ns}\n".encode())
    return digest.hexdigest()


def _get_option(settings, dataset_name: str, data_type: str, key: str) -> PreparedInputOption:
    options = [opt for opt in list_prepared_inputs(settings, dataset_name, data_type=data_type)
               if opt.output_key == key]
    if len(options) != 1:
        raise ValueError(f"Choose an explicit, unique prepared output key; {key!r} is not unambiguous.")
    return options[0]


def prepared_pair_compatibility_warnings(
    input_opt: PreparedInputOption, target_opt: PreparedInputOption,
) -> tuple[str, ...]:
    """Advisory loader compatibility for a prepared input/GT pair.

    The YAML has one ``data.data_format`` describing the input. Pairing is
    validated independently of this advisory; unsupported or unverified
    combinations remain selectable until loaders have explicit target rules.
    No TIFFs are decoded by this check.
    """
    source = input_opt.data_format
    target = target_opt.data_format
    if source == target:
        return ()
    # Multi-SNR loading selects planes from the input stack and can broadcast
    # a YX reference across selected SNR indices.
    if source == "mltpl_snr" and target == "single" and target_opt.axes.upper() == "YX":
        return ()
    if source == "timelapse" and target == "single" and target_opt.axes.upper() == "YX":
        return (
            "Input/GT compatibility: timelapse input with a single-image GT "
            "is not fully supported by the current temporal loader. "
            "Training may fail or pair targets incorrectly; inspect the loaded data.",
        )
    return (
        f"Input/GT compatibility: {source} input with {target} GT has not "
        "been verified with the current training loader. Training may fail "
        "or pair targets incorrectly; inspect the loaded data.",
    )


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
        if target.preprocess_root != inp.preprocess_root:
            raise ValueError("Input and target must use the same preprocessing root.")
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
    warnings = tuple(dict.fromkeys((
        *inp.warnings, *(target.warnings if target else ()),
        *(prepared_pair_compatibility_warnings(inp, target) if target else ()),
    )))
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
    ``revision`` detects later changes to the registry or TIFF inventory.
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
        """Overlay fields for effective training YAML, not applied to the source here."""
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
        if target.preprocess_root != inp.preprocess_root:
            raise ValueError("Input and target must use the same preprocessing root.")
        _validate_pairing(inp, target)
    paths = Paths(settings)
    dataset_dir = paths.dataset_dir(dataset_name=dataset_name, usage="training").resolve()
    relative = inp.preprocess_root.relative_to(dataset_dir).as_posix()
    warnings = tuple(dict.fromkeys((
        *inp.warnings, *(target.warnings if target else ()),
        *(prepared_pair_compatibility_warnings(inp, target) if target else ()),
    )))
    readiness = PreparedReadiness.PREPROCESSED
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
    "PreparedTrainingSelection", "list_prepared_inputs", "prepared_pair_compatibility_warnings",
    "preview_prepared_dataset_change", "apply_prepared_dataset_change",
    "select_prepared_training_data", "validate_prepared_training_selection",
]
