"""Qt-independent benchmark preprocessing preflight and execution.

This is an adapter for existing PreprocessRun: no alternate pipelines, split
algorithms, registries or output writers. UI callers may execute in a worker.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import yaml
from typing import TYPE_CHECKING, Any, Mapping

from lisai.config.io.config_paths import ConfigPathResolver
from lisai.config.io.yaml import load_yaml
from lisai.data.dataset_registry import load_dataset_registry
from lisai.infra.paths import Paths
from lisai.preprocess.core.config import PreprocessConfig
from lisai.preprocess.pipelines import PIPELINES_REGISTRY
from lisai.preprocess.run_preprocess import PreprocessRun

if TYPE_CHECKING:
    from lisai.config.settings import Settings
    from lisai.preprocess.reporting import PreprocessReporter


@dataclass(frozen=True)
class PreprocessPipelineOption:
    name: str
    data_types: tuple[str, ...]
    formats: tuple[str, ...]


@dataclass(frozen=True)
class PreprocessConfigSource:
    name: str
    path: Path
    packaged: bool


@dataclass(frozen=True)
class PreprocessingPreflight:
    dataset_name: str
    pipeline: str
    data_type: str
    data_format: str
    split_mode: str | None
    source_items: int
    source_files: tuple[Path, ...]
    source_signature: tuple[tuple[str, int, int], ...]
    output_root: Path
    output_paths: tuple[tuple[str, str, str], ...]  # key, path, role
    existing_output: bool
    warnings: tuple[str, ...]
    config: dict[str, Any]
    config_source: Path | None
    config_revision: str | None
    config_digest: str
    workspace_root: Path


def list_preprocess_pipelines() -> tuple[PreprocessPipelineOption, ...]:
    return tuple(
        PreprocessPipelineOption(
            name, tuple(sorted(pipeline.supported_data_types)), tuple(sorted(pipeline.supported_fmts)),
        )
        for name, pipeline in sorted(PIPELINES_REGISTRY.items())
    )


def list_preprocess_config_sources(settings: Settings) -> tuple[PreprocessConfigSource, ...]:
    resolver = ConfigPathResolver("preprocess", stg=settings)
    return tuple(
        PreprocessConfigSource(name, Path(resolver.resolve_reference(name).location),
                               name.startswith("templates/"))
        for name in resolver.available()
    )


def _config_arg(config: Mapping[str, Any] | str | Path, settings) -> tuple[dict, Path | None, str | None]:
    if isinstance(config, Mapping):
        return dict(config), None, None
    resolver = ConfigPathResolver("preprocess", stg=settings)
    ref = resolver.resolve_reference(config)
    if ref is None:
        raise FileNotFoundError(config)
    path = Path(ref.location)
    content = path.read_bytes()
    body = load_yaml(path)
    if not isinstance(body, dict):
        raise ValueError("Preprocessing configuration must be a mapping.")
    return body, path, hashlib.sha256(content).hexdigest()


def _file_signature(paths: tuple[Path, ...]) -> tuple[tuple[str, int, int], ...]:
    return tuple(sorted((str(path.resolve()), path.stat().st_size, path.stat().st_mtime_ns)
                        for path in paths))


def preview_preprocessing(
    config: Mapping[str, Any] | str | Path, *, settings: Settings,
) -> PreprocessingPreflight:
    """Validate a real pipeline, enumerate its source and preview all outputs.

    No output folders, logs or registry records are written during preview.
    """
    cfg, source_path, source_revision = _config_arg(config, settings)
    validated = PreprocessConfig.model_validate(cfg)
    if validated.usage != "training":
        raise ValueError("Benchmark preprocessing requires usage='training'.")
    paths = Paths(settings)
    from .quick_snapshots import _safe_component
    _safe_component(validated.dataset_name, label="dataset name")
    _safe_component(validated.data_type, label="data type")
    info = load_dataset_registry(paths.dataset_registry_path()).get(validated.dataset_name)
    if info is None:
        raise ValueError(
            f"Benchmark dataset {validated.dataset_name!r} must be registered first. "
            "Use register_training_dataset_source()."
        )
    if info.get("usage", "training") != "training" or info.get("for_training", True) is False:
        raise ValueError(f"Dataset {validated.dataset_name!r} is not registered for training.")
    declared = info.get("sources", {})
    if isinstance(declared, dict) and declared and validated.data_type not in declared:
        raise ValueError(f"No registered source of data type {validated.data_type!r} for this dataset.")
    run = PreprocessRun.from_cfg(cfg, paths=paths)
    pipeline = run._build_pipeline()  # existing compatibility and typed pipeline config validation
    spec = pipeline.output_spec()
    source = pipeline.build_source(run=run)
    items = list(source.iter_items())
    if not items:
        raise ValueError("No source recordings match the preprocessing configuration.")
    files = tuple(sorted({path.resolve() for item in items for path in item.paths}
                         | {path.resolve() for item in items for path in item.auxiliary_paths.values()}))
    for path in files:
        if not path.is_file():
            raise FileNotFoundError(f"Preprocess source file missing: {path}")
    existing = run.existing_output()
    warnings = []
    if existing.exists:
        warnings.append(existing.describe())
    if not validated.split.enabled:
        warnings.append("Splitting disabled: output will not have train/val folders and is not prepared-training ready.")
    if not validated.log.enabled:
        warnings.append("Preprocess log disabled: this run will not save its usual preprocessing log; prepared-data readiness depends on train/val TIFF folders, not log presence.")
    return PreprocessingPreflight(
        dataset_name=validated.dataset_name,
        pipeline=validated.pipeline, data_type=validated.data_type,
        data_format=validated.fmt,
        split_mode=validated.split.mode if validated.split.enabled else None,
        source_items=len(items), source_files=files,
        source_signature=_file_signature(files),
        output_root=existing.preprocess_dir.resolve(),
        output_paths=tuple((o.key, spec.folder_for(o.key), o.role) for o in spec.outputs),
        existing_output=existing.exists, warnings=tuple(warnings),
        config=cfg, config_source=source_path, config_revision=source_revision,
        config_digest=hashlib.sha256(yaml.safe_dump(cfg, sort_keys=True).encode("utf-8")).hexdigest(),
        workspace_root=paths.workspace_root(),
    )


def run_preprocessing(
    preview: PreprocessingPreflight, *, settings: Settings,
    overwrite: bool = False, approved_output_dir: str | Path | None = None,
    reporter: PreprocessReporter | None = None,
):
    """Execute an unchanged preflight using PreprocessRun.

    Existing data can only be removed if the caller explicitly names its exact
    existing output directory. The backend remains responsible for deletion.
    """
    if (hashlib.sha256(yaml.safe_dump(preview.config, sort_keys=True).encode("utf-8")).hexdigest()
            != preview.config_digest):
        raise RuntimeError("Preprocess configuration changed since preview; preview again.")
    if Paths(settings).workspace_root() != preview.workspace_root:
        raise RuntimeError("Workspace changed since preprocessing preview.")
    if preview.config_source is not None:
        if (not preview.config_source.is_file()
                or hashlib.sha256(preview.config_source.read_bytes()).hexdigest() != preview.config_revision):
            raise RuntimeError("Preprocess configuration changed since preview; preview again.")
    current = preview_preprocessing(preview.config, settings=settings)
    if (current.source_signature != preview.source_signature
            or current.output_root != preview.output_root
            or current.output_paths != preview.output_paths):
        raise RuntimeError("Preprocess inputs or output layout changed since preview; preview again.")
    if overwrite:
        if approved_output_dir is None or Path(approved_output_dir).expanduser().resolve() != preview.output_root:
            raise ValueError(
                f"Explicit overwrite confirmation must identify this directory: {preview.output_root}"
            )
    if current.existing_output and not overwrite:
        raise FileExistsError(f"Preprocess output already exists: {current.output_root}")
    return PreprocessRun.from_cfg(preview.config, paths=Paths(settings)).execute(
        overwrite=overwrite, reporter=reporter,
    )


__all__ = [
    "PreprocessPipelineOption", "PreprocessConfigSource", "PreprocessingPreflight",
    "list_preprocess_pipelines", "list_preprocess_config_sources",
    "preview_preprocessing", "run_preprocessing",
]
