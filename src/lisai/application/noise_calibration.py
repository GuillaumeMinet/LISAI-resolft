"""Qt-independent pairing, TIFF loading and unsaved histogram computation.

Only the separate-reference/observation TIFF source mode is implemented. Other
loaders can later provide accepted ``ImagePair`` objects to the same numerical
pipeline without changing histogram creation or the Qt editor.
"""
from __future__ import annotations

from lisai.infra.cancellation import check_cancelled

import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import tifffile


TIFF_SUFFIXES = frozenset({".tif", ".tiff"})
TiffSource = str | Path | Sequence[str | Path]
ResolvedSource = Path | tuple[Path, ...]
PAIRING_STRATEGIES = ("exact", "partial", "name_sorting")
_ROLE_TOKENS = frozenset({"gt", "ref", "reference", "signal", "clean", "noisy", "noise", "obs", "observation"})


@dataclass(frozen=True)
class ImagePair:
    reference: Path
    observation: Path


@dataclass(frozen=True)
class PairProposal:
    reference: Path
    observation: Path | None
    candidates: tuple[Path, ...]
    status: str  # proposed / ambiguous / unmatched


@dataclass(frozen=True)
class PairingPlan:
    reference_source: ResolvedSource
    observation_source: ResolvedSource
    strategy: str
    references: tuple[Path, ...]
    observations: tuple[Path, ...]
    proposals: tuple[PairProposal, ...]
    unmatched_observations: tuple[Path, ...]

    def display_name(self, path: Path, *, reference: bool) -> str:
        source = self.reference_source if reference else self.observation_source
        if isinstance(source, tuple):
            # Distinguish equal filenames selected from different directories.
            return str(path) if sum(p.name == path.name for p in source) > 1 else path.name
        return path.name if source.is_file() else path.relative_to(source).as_posix()


def _natural_key(value: str) -> tuple:
    return tuple((1, int(chunk)) if chunk.isdigit() else (0, chunk.casefold())
                 for chunk in re.split(r"(\d+)", value))


def _resolve_source(source: TiffSource) -> ResolvedSource:
    if isinstance(source, (str, Path)):
        return Path(source).expanduser().resolve()
    paths = tuple(Path(path).expanduser().resolve() for path in source)
    if not paths:
        raise ValueError("Select at least one TIFF file")
    if len(set(paths)) != len(paths):
        raise ValueError("A TIFF file was selected more than once")
    return paths


def discover_tiffs(source: TiffSource) -> tuple[Path, ...]:
    """Find selected TIFFs or discover a folder, without reading pixel data."""
    source = _resolve_source(source)
    if isinstance(source, tuple):
        for path in source:
            if not path.is_file() or path.suffix.casefold() not in TIFF_SUFFIXES:
                raise ValueError(f"Expected an existing TIFF file: {path}")
        return tuple(sorted(source, key=lambda p: _natural_key(f"{p.name}/{p}")))
    if source.is_file():
        if source.suffix.casefold() not in TIFF_SUFFIXES:
            raise ValueError(f"Expected a TIFF file: {source}")
        return (source,)
    if not source.is_dir():
        raise FileNotFoundError(f"TIFF source not found: {source}")
    images = [p for p in source.rglob("*") if p.is_file() and p.suffix.casefold() in TIFF_SUFFIXES]
    if not images:
        raise ValueError(f"No TIFF files found in {source}")
    return tuple(sorted(images, key=lambda p: _natural_key(p.relative_to(source).as_posix())))


def _exact_key(path: Path, source: ResolvedSource) -> str:
    # Explicit file lists match by filename; folders retain relative directories.
    relative = path.name if isinstance(source, tuple) or source.is_file() else path.relative_to(source).as_posix()
    return str(Path(relative).with_suffix("")).casefold()


def _partial_key(path: Path, source: ResolvedSource) -> tuple[str, ...]:
    relative = _exact_key(path, source)
    tokens = re.findall(r"[a-z]+|\d+", relative)
    return tuple(token for token in tokens if token not in _ROLE_TOKENS)


def _single_explicit_file(source: ResolvedSource) -> bool:
    return len(source) == 1 if isinstance(source, tuple) else source.is_file()


def plan_tiff_pairs(
    reference_source: TiffSource,
    observation_source: TiffSource,
    *,
    strategy: str = "exact",
) -> PairingPlan:
    """Propose correspondences; caller must review and confirm them before loading.

    A single explicitly selected file on each side always forms one pair,
    regardless of filenames. Multiple selected files (or folders) use the chosen
    matching strategy and retain ambiguities instead of guessing.
    """
    if strategy not in PAIRING_STRATEGIES:
        raise ValueError(f"Unknown pairing strategy: {strategy!r}")
    reference_source = _resolve_source(reference_source)
    observation_source = _resolve_source(observation_source)
    refs = discover_tiffs(reference_source)
    obs = discover_tiffs(observation_source)
    proposals = []
    used: set[Path] = set()

    if _single_explicit_file(reference_source) and _single_explicit_file(observation_source):
        proposals.append(PairProposal(refs[0], obs[0], (obs[0],), "proposed"))
        used.add(obs[0])
    elif strategy == "name_sorting":
        for index, ref in enumerate(refs):
            selected = obs[index] if index < len(obs) else None
            proposals.append(PairProposal(ref, selected, (selected,) if selected else (),
                                          "proposed" if selected else "unmatched"))
            if selected is not None:
                used.add(selected)
    else:
        # Build a key index. Non-unique keys intentionally remain ambiguous.
        key_fn = _exact_key if strategy == "exact" else _partial_key
        indexed: dict[object, list[Path]] = {}
        for o in obs:
            key = key_fn(o, observation_source)
            if key:
                indexed.setdefault(key, []).append(o)
        # A shared key with several references is ambiguous even if it has a
        # single matching observation (no duplicate auto-assignments).
        ref_counts: dict[object, int] = {}
        for ref in refs:
            key = key_fn(ref, reference_source)
            if key:
                ref_counts[key] = ref_counts.get(key, 0) + 1
        for ref in refs:
            key = key_fn(ref, reference_source)
            options = tuple(indexed.get(key, ())) if key else ()
            unique = len(options) == 1 and ref_counts.get(key, 0) == 1
            chosen = options[0] if unique else None
            status = "proposed" if chosen else "ambiguous" if options else "unmatched"
            proposals.append(PairProposal(ref, chosen, options, status))
            if chosen is not None:
                used.add(chosen)

    return PairingPlan(reference_source, observation_source, strategy, refs, obs,
                       tuple(proposals), tuple(o for o in obs if o not in used))


def accept_pairs(plan: PairingPlan, selections: Mapping[Path, Path | None]) -> tuple[ImagePair, ...]:
    """Freeze user-reviewed selections; reject duplicate/foreign observations."""
    chosen = []
    used: set[Path] = set()
    for proposal in plan.proposals:
        observation = selections.get(proposal.reference)
        if observation is None:
            continue
        if observation not in plan.observations:
            raise ValueError(f"Observation is not in the selected source: {observation}")
        if observation in used:
            raise ValueError(f"Observation selected more than once: {observation.name}")
        used.add(observation)
        chosen.append(ImagePair(proposal.reference, observation))
    if not chosen:
        raise ValueError("Select at least one reference/observation pair")
    return tuple(chosen)


def load_pair_images(pair: ImagePair) -> tuple[np.ndarray, np.ndarray]:
    """Read one pair of matching YX/NYX TIFFs for preview (Qt-independent)."""
    ref = _read_tiff(pair.reference)
    obs = _read_tiff(pair.observation)
    if ref.shape != obs.shape:
        raise ValueError(f"Mismatched TIFF pair: {pair.reference.name} {ref.shape} != "
                         f"{pair.observation.name} {obs.shape}")
    return ref, obs


def read_pair_preview(pair: ImagePair, *, frame: int = 0) -> tuple[np.ndarray, np.ndarray, int]:
    """Read a representative frame; heavy TIFF decoding can run in a Qt worker."""
    ref, obs = load_pair_images(pair)
    n = 1 if ref.ndim == 2 else ref.shape[0]
    if not 0 <= frame < n:
        raise IndexError(f"Frame {frame} outside 0..{n-1}")
    return ((ref if ref.ndim == 2 else ref[frame]).copy(),
            (obs if obs.ndim == 2 else obs[frame]).copy(), n)


def _read_tiff(path: Path) -> np.ndarray:
    image = np.asarray(tifffile.imread(path), dtype=np.float32)
    if image.ndim not in (2, 3) or not all(image.shape):
        raise ValueError(f"Unsupported TIFF shape in {path}: {image.shape}; expected YX or NYX")
    return image


def load_paired_images(pairs: Sequence[ImagePair]) -> tuple[np.ndarray, np.ndarray]:
    """Load accepted YX/NYX TIFFs into aligned (N,Y,X) arrays.

    The two sides of each pair must have identical shape; different pairs may
    contain different frame counts, but must have the same spatial dimensions.
    """
    if not pairs:
        raise ValueError("No accepted calibration pairs")
    references, observations = [], []
    spatial_shape = None
    for pair in pairs:
        check_cancelled()
        reference = _read_tiff(pair.reference)
        observation = _read_tiff(pair.observation)
        if reference.shape != observation.shape:
            raise ValueError(f"Pair {pair.reference.name} / {pair.observation.name} "
                             f"has incompatible shapes: {reference.shape} vs {observation.shape}")
        if spatial_shape is None:
            spatial_shape = reference.shape[-2:]
        if reference.shape[-2:] != spatial_shape:
            raise ValueError(f"Spatial dimensions differ in {pair.reference}: "
                             f"{reference.shape[-2:]} != {spatial_shape}")
        references.append(reference[None] if reference.ndim == 2 else reference)
        observations.append(observation[None] if observation.ndim == 2 else observation)
    return np.concatenate(references, axis=0), np.concatenate(observations, axis=0)


@dataclass(frozen=True)
class HistogramOptions:
    """Subset of NoiseModelOptions owned by the histogram stage."""
    norm_sig_to_obs: bool = True
    normalize_everything: bool = True
    clip: float | None = -3.0
    crop_size: tuple[int, int] | None = None
    histogram_bins: int = 256

    def __post_init__(self):
        from lisai.noise_models import NoiseModelOptions
        NoiseModelOptions(**asdict(self))


@dataclass(frozen=True)
class HistogramResult:
    histogram: np.ndarray
    norm_prm: dict[str, object]
    pair_count: int
    frame_count: int
    spatial_shape: tuple[int, int]
    min_signal: float
    max_signal: float
    avg_signal: float
    avg_observation: float


def create_histogram(pairs: Sequence[ImagePair], *, options: HistogramOptions | None = None) -> HistogramResult:
    """Compute the existing HDN histogram without writing/publishing a model."""
    from lisai.data.noise_model.core import (
        clip_crop_pair, make_noise_histogram, prepare_noise_model_data,
    )

    options = options or HistogramOptions()
    check_cancelled()
    reference, observation = load_paired_images(pairs)
    reference, observation = clip_crop_pair(reference, observation,
        clip=options.clip, crop_size=options.crop_size)
    prepared = prepare_noise_model_data(
        list(reference), list(observation), noise_level=0,
        norm_sig_to_obs=options.norm_sig_to_obs,
        normalize_everything=options.normalize_everything,
        clip=options.clip,
    )
    check_cancelled()
    histogram = make_noise_histogram(prepared, bins=options.histogram_bins)
    check_cancelled()
    return HistogramResult(
        histogram=histogram,
        norm_prm=prepared.norm_prm,
        pair_count=len(pairs),
        frame_count=len(reference),
        spatial_shape=tuple(reference.shape[-2:]),
        min_signal=prepared.min_signal,
        max_signal=prepared.max_signal,
        avg_signal=prepared.avg_sig,
        avg_observation=prepared.avg_obs,
    )


__all__ = [
    "PAIRING_STRATEGIES", "ImagePair", "PairProposal", "PairingPlan", "HistogramOptions",
    "HistogramResult", "discover_tiffs", "plan_tiff_pairs", "accept_pairs",
    "load_pair_images", "read_pair_preview", "load_paired_images", "create_histogram",
    "GMMOptions", "FittedGMMResult", "prepare_fitting_data", "fit_session_gmm",
    "read_fitted_gmm", "save_session_noise_model", "legacy_metadata_preview", "create_legacy_metadata",
]

@dataclass(frozen=True)
class GMMOptions:
    """GMM-stage settings; the histogram's scientific settings remain separate."""

    gmm_n_gaussian: int = 5
    gmm_n_coeff: int = 4
    gmm_n_epochs: int = 3000
    gmm_learning_rate: float = 0.05
    gmm_batch_size: int = 250_000
    gmm_min_sigma: float = 1.0
    save_gmm_plot: bool = False
    gmm_plot_points: int = 15
    gmm_plot_max_columns: int = 4

    def __post_init__(self):
        from lisai.noise_models import NoiseModelOptions
        NoiseModelOptions(**asdict(self))


@dataclass(frozen=True)
class FittedGMMResult:
    """Finished, unsaved model parameters returned across the process boundary."""

    parameters: dict[str, np.ndarray]
    plot_png: bytes | None = None
    plot_svg: bytes | None = None


def prepare_fitting_data(pairs: Sequence[ImagePair], *, options: HistogramOptions):
    """Recreate the histogram stage's prepared arrays for the existing GMM fitter."""
    from lisai.data.noise_model.core import clip_crop_pair, prepare_noise_model_data

    check_cancelled()
    reference, observation = load_paired_images(pairs)
    reference, observation = clip_crop_pair(reference, observation,
        clip=options.clip, crop_size=options.crop_size)
    return prepare_noise_model_data(
        list(reference), list(observation), noise_level=0,
        norm_sig_to_obs=options.norm_sig_to_obs,
        normalize_everything=options.normalize_everything, clip=options.clip,
    )


def fit_session_gmm(
    pairs: Sequence[ImagePair], *, histogram_options: HistogramOptions,
    histogram: np.ndarray, histogram_metadata: Mapping[str, object],
    options: GMMOptions, scratch_dir: Path, device: str = "auto",
) -> FittedGMMResult:
    """Fit inside caller-owned *private scratch*; never publish a noise model.

    The original TIFF pairs are reloaded as agreed.  Comparing available
    normalization statistics helps catch accidentally changed inputs without
    creating a new preflight or requiring full-file hashes.
    """
    from lisai.data.noise_model.core import NoiseModelFitParameters, fit_noise_model
    from lisai.data.noise_model.io import save_gmm_parameters
    from lisai.noise_models import _resolve_device

    prepared = prepare_fitting_data(pairs, options=histogram_options)
    check_cancelled()
    for key, current in (("min_signal", prepared.min_signal),
                         ("max_signal", prepared.max_signal)):
        previous = histogram_metadata.get(key)
        if previous is None or not np.isclose(float(previous), current, rtol=1e-5, atol=1e-7):
            raise ValueError("Calibration inputs changed since histogram creation; recreate the histogram")
    for key in ("avgObs", "stdObs", "avgSig", "stdSig"):
        previous = histogram_metadata.get("norm_prm", {}).get(key)
        if previous is None or not np.isclose(float(previous), float(prepared.norm_prm[key]),
                                              rtol=1e-5, atol=1e-7):
            raise ValueError("Calibration normalization changed since histogram creation; recreate the histogram")
    histogram = np.asarray(histogram)
    if histogram.ndim != 3 or histogram.shape[0] != 3 or histogram.shape[1:] != (
        histogram_options.histogram_bins, histogram_options.histogram_bins
    ):
        raise ValueError("Histogram dimensions do not match the current settings")

    scratch_dir = Path(scratch_dir)
    scratch_dir.mkdir(parents=True, exist_ok=True)
    selected_device = _resolve_device(device)
    print(f"Fitting {options.gmm_n_epochs} epochs on {selected_device}; "
          "loss values are printed by the existing GMM trainer", flush=True)
    fit = fit_noise_model(
        prepared,
        params=NoiseModelFitParameters(
            histogram_bins=histogram_options.histogram_bins,
            gmm_n_gaussian=options.gmm_n_gaussian,
            gmm_n_coeff=options.gmm_n_coeff,
            gmm_n_epochs=options.gmm_n_epochs,
            gmm_learning_rate=options.gmm_learning_rate,
            gmm_batch_size=options.gmm_batch_size,
            gmm_min_sigma=options.gmm_min_sigma,
            gmm_name="GMM",
        ),
        save_dir=scratch_dir, device=selected_device, histogram=histogram,
    )
    check_cancelled()
    gmm_path = save_gmm_parameters(fit.gmm, scratch_dir / "GMM.npz")
    if options.save_gmm_plot:
        from lisai.data.noise_model.plotting import render_gmm_diagnostics
        try:
            render_gmm_diagnostics(
                gmm_path=gmm_path, histogram=histogram, min_signal=prepared.min_signal,
                max_signal=prepared.max_signal,
                histogram_bins=histogram_options.histogram_bins,
                device=selected_device, plot_points=options.gmm_plot_points,
                plot_max_columns=options.gmm_plot_max_columns, save=True, display=False,
            )
        except Exception as exc:
            # Optional diagnostics must never invalidate a successfully fit GMM.
            print(f"Diagnostic plot unavailable: {exc}", flush=True)
    check_cancelled()
    print("GMM fitting completed; result is unsaved", flush=True)
    return read_fitted_gmm(scratch_dir)


def read_fitted_gmm(scratch_dir: Path) -> FittedGMMResult:
    """Read a completed scratch result into memory before deleting scratch."""
    root = Path(scratch_dir)
    with np.load(root / "GMM.npz", allow_pickle=False) as archive:
        expected = ("trained_weight", "min_signal", "max_signal", "min_sigma")
        missing = set(expected) - set(archive.files)
        if missing:
            raise ValueError(f"Fitted GMM is missing required parameters: {sorted(missing)}")
        parameters = {key: np.array(archive[key], copy=True) for key in expected}
    png = root / "GMM_plot.png"
    svg = root / "GMM_plot.svg"
    return FittedGMMResult(parameters, png.read_bytes() if png.is_file() else None,
                           svg.read_bytes() if svg.is_file() else None)


def _safe_model_name(name: str) -> None:
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name) or name.endswith("."):
        raise ValueError("Model name must be a safe directory component (letters, digits, _, - or .)")


def save_session_noise_model(
    *, settings, name: str, pairs: Sequence[ImagePair], pairing_strategy: str,
    histogram_options: HistogramOptions, histogram_result: HistogramResult,
    fit_options: GMMOptions, fitted: FittedGMMResult, numbered: bool = False,
) -> Path:
    """Explicitly publish a *complete* saved model with atomic staging.

    Failure leaves the session result untouched and does not create a model
    catalog entry.  Existing names are never overwritten.
    """
    import json
    from datetime import datetime, timezone
    from lisai.infra.paths import Paths
    from lisai.data.noise_model.io import (
        save_histogram, save_norm_prm, save_text, staged_noise_model_output,
    )

    _safe_model_name(name)
    if not pairs:
        raise ValueError("Cannot save a model without accepted TIFF pairs")
    if histogram_result.histogram.ndim != 3 or histogram_result.histogram.shape[0] != 3:
        raise ValueError("Cannot save an invalid histogram")
    required = ("trained_weight", "min_signal", "max_signal", "min_sigma")
    if any(key not in fitted.parameters for key in required):
        raise ValueError("Cannot save incomplete GMM parameters")
    root = Paths(settings).noise_model_dir(noiseModel_name=name)
    with staged_noise_model_output(root, overwrite=False, numbered=numbered) as (work, destination):
        save_histogram(work / "Histogram.npy", histogram_result.histogram)
        np.savez(work / "GMM.npz", **{key: fitted.parameters[key] for key in required})
        save_norm_prm(work / "norm_prm.json", histogram_result.norm_prm)
        info = (
            f"{datetime.now().strftime('%d/%m/%Y - %Hh%Mm%Ss')}\nNoise Model Info\n\n"
            f"Source: paired TIFFs ({pairing_strategy})\n"
            f"Reference path: {pairs[0].reference.parent}\n"
            f"Observation path: {pairs[0].observation.parent}\n"
            f"Number of pairs: {histogram_result.pair_count}\n"
            f"Number of paired frames: {histogram_result.frame_count}\n"
            f"Clip: {histogram_options.clip}\n"
            f"Normalized signal to observation: {histogram_options.norm_sig_to_obs}\n"
            f"Normalized everything: {histogram_options.normalize_everything}\n"
            f"Histogram bins: {histogram_options.histogram_bins}\n"
            f"Crop Size: {histogram_options.crop_size}\n"
            f"GMM parameters: #{fit_options.gmm_n_gaussian} gaussian, #{fit_options.gmm_n_coeff} coeff\n"
            f"GMM training params: #{fit_options.gmm_n_epochs}, learning rate {fit_options.gmm_learning_rate}\n"
        )
        save_text(work / "info.txt", info)
        metadata = {
            "schema_version": 1,
            "saved_at": datetime.now(timezone.utc).isoformat(),
            "name": destination.name,
            "source_mode": "separate_tiffs",
            "pairing_strategy": pairing_strategy,
            "pair_count": len(pairs),
            "pairs": [{"reference": str(p.reference), "observation": str(p.observation)} for p in pairs],
            "histogram_parameters": asdict(histogram_options),
            "histogram_stats": {"frame_count": histogram_result.frame_count,
                                "spatial_shape": histogram_result.spatial_shape,
                                "min_signal": histogram_result.min_signal,
                                "max_signal": histogram_result.max_signal},
            "gmm_parameters": asdict(fit_options),
        }
        try:
            from importlib.metadata import PackageNotFoundError, version
            metadata["lisai_version"] = version("lisai")
        except PackageNotFoundError:
            pass  # Source checkout without installed package: do not invent a version.
        (work / "calibration.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        if fitted.plot_png:
            (work / "GMM_plot.png").write_bytes(fitted.plot_png)
        if fitted.plot_svg:
            (work / "GMM_plot.svg").write_bytes(fitted.plot_svg)
        for filename in ("Histogram.npy", "GMM.npz", "norm_prm.json", "info.txt", "calibration.json"):
            path = work / filename
            if not path.is_file() or not path.stat().st_size:
                raise RuntimeError(f"Calibration did not write required artifact: {path}")
    return destination


def legacy_metadata_preview(model_dir: Path) -> dict[str, object]:
    """Recover only simple known fields from a legacy info.txt, never guesses."""
    path = Path(model_dir) / "info.txt"
    lines = path.read_text(encoding="utf-8").splitlines()
    keys = {
        "Dataset": "dataset", "Signal data path": "reference_path",
        "Observation data path": "observation_path", "Number of pairs": "pair_count",
        "Clip": "clip", "Histogram bins": "histogram_bins",
        "Normalized everything": "normalize_everything",
        "Normalized signal to observation": "norm_sig_to_obs",
    }
    recovered: dict[str, object] = {}
    for line in lines:
        if ":" not in line:
            continue
        name, value = line.split(":", 1)
        if name.strip() not in keys or not value.strip():
            continue
        field = keys[name.strip()]
        value = value.strip()
        if field in ("pair_count", "histogram_bins"):
            try:
                recovered[field] = int(value)
            except ValueError:
                continue
        elif field in ("normalize_everything", "norm_sig_to_obs"):
            if value in ("True", "False"):
                recovered[field] = value == "True"
        else:
            recovered[field] = value
    return {"schema_version": 1, "legacy_source": "info.txt", "recovered": recovered}


def create_legacy_metadata(model_dir: Path) -> Path:
    """Opt-in metadata for an existing model; never touch fitted artifacts."""
    import json
    model_dir = Path(model_dir)
    destination = model_dir / "calibration.json"
    metadata = legacy_metadata_preview(model_dir)
    with destination.open("x", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)
    return destination
