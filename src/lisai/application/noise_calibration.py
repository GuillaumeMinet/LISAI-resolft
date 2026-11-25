"""Qt-independent pairing, TIFF loading and unsaved histogram computation.

Only the separate-reference/observation TIFF source mode is implemented. Other
loaders can later provide accepted ``ImagePair`` objects to the same numerical
pipeline without changing histogram creation or the Qt editor.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import tifffile


TIFF_SUFFIXES = frozenset({".tif", ".tiff"})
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
    reference_source: Path
    observation_source: Path
    strategy: str
    references: tuple[Path, ...]
    observations: tuple[Path, ...]
    proposals: tuple[PairProposal, ...]
    unmatched_observations: tuple[Path, ...]

    def display_name(self, path: Path, *, reference: bool) -> str:
        source = self.reference_source if reference else self.observation_source
        return path.name if source.is_file() else path.relative_to(source).as_posix()


def _natural_key(value: str) -> tuple:
    return tuple((1, int(chunk)) if chunk.isdigit() else (0, chunk.casefold())
                 for chunk in re.split(r"(\d+)", value))


def discover_tiffs(source: str | Path) -> tuple[Path, ...]:
    """Find TIFFs without reading/decompressing their pixel data."""
    source = Path(source).expanduser().resolve()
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


def _exact_key(path: Path, source: Path) -> str:
    # .tif and .tiff represent the same stem; relative directories remain significant.
    relative = path.name if source.is_file() else path.relative_to(source).as_posix()
    return str(Path(relative).with_suffix("")).casefold()


def _partial_key(path: Path, source: Path) -> tuple[str, ...]:
    relative = _exact_key(path, source)
    tokens = re.findall(r"[a-z]+|\d+", relative)
    return tuple(token for token in tokens if token not in _ROLE_TOKENS)


def plan_tiff_pairs(
    reference_source: str | Path,
    observation_source: str | Path,
    *,
    strategy: str = "exact",
) -> PairingPlan:
    """Propose correspondences; caller must review and confirm them before loading.

    A single explicitly selected file on each side always forms one pair,
    regardless of filenames. Folder modes retain ambiguities instead of guessing.
    """
    if strategy not in PAIRING_STRATEGIES:
        raise ValueError(f"Unknown pairing strategy: {strategy!r}")
    reference_source = Path(reference_source).expanduser().resolve()
    observation_source = Path(observation_source).expanduser().resolve()
    if reference_source.is_file() != observation_source.is_file():
        raise ValueError("Choose two TIFF files or two TIFF folders, not one of each")
    refs = discover_tiffs(reference_source)
    obs = discover_tiffs(observation_source)
    proposals = []
    used: set[Path] = set()

    if reference_source.is_file():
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
    reference, observation = load_paired_images(pairs)
    reference, observation = clip_crop_pair(reference, observation,
        clip=options.clip, crop_size=options.crop_size)
    prepared = prepare_noise_model_data(
        list(reference), list(observation), noise_level=0,
        norm_sig_to_obs=options.norm_sig_to_obs,
        normalize_everything=options.normalize_everything,
        clip=options.clip,
    )
    histogram = make_noise_histogram(prepared, bins=options.histogram_bins)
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
]
