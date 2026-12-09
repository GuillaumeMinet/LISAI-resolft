"""LISAI Restore — ImProcess drop-in inference plugin.

Stable release candidate; uses shared LISAI Qt inference controls and predict().
ImProcess owns execution, cancellation, result calibration and publication.

LISAI and Qt imports remain lazy for plugin discovery.
"""
from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict, is_dataclass
from pathlib import Path
from time import perf_counter
from weakref import WeakSet, ref

import numpy as np

from imswitch.improcess.model.result import ProcessingResult
from imswitch.improcess.processors.base import Processor

PLUGIN_VERSION = '1.0.0'
LISAI_REQUIREMENT = 'lisai[qt]>=0.2.0,<0.3'
_HOST_KEY = 'restore'


def _require_lisai(*, gui=False):
    """Check release compatibility lazily; never prevent plugin discovery."""
    from importlib.metadata import PackageNotFoundError, version
    from packaging.specifiers import SpecifierSet

    try:
        installed = version("lisai")
    except PackageNotFoundError:
        installed = None
    instruction = (
        f'Install or update LISAI in the ImSwitch2 Python environment: '
        f'python -m pip install "{LISAI_REQUIREMENT}". Restart ImSwitch2 afterwards. '
        'For GPU support, use a compatible CUDA-enabled PyTorch build (https://pytorch.org/get-started/locally/).'
    )
    if installed is None:
        raise RuntimeError(f"LISAI is not installed. {instruction}")
    if installed not in SpecifierSet(">=0.2.0,<0.3"):
        raise RuntimeError(f"Unsupported LISAI version {installed}. {instruction}")
    try:
        from lisai.application.workspace import validate_workspace, create_workspace
        from lisai import predict, HDNPerformanceOptions, HDNOutOfMemoryError
        _ = (validate_workspace, create_workspace, predict, HDNPerformanceOptions, HDNOutOfMemoryError)
        if gui:
            from lisai.qt.inference import InferenceControlsWidget
            from lisai.qt.model_manager import ModelManagerWidget
            for name in ("get_values", "set_values", "set_settings", "set_running", "set_diagnostics"):
                getattr(InferenceControlsWidget, name)
            _ = ModelManagerWidget
    except (ImportError, AttributeError, OSError, RuntimeError) as exc:
        label = f"LISAI {installed}" if installed else "LISAI"
        raise RuntimeError(f"{label} is missing the required API or dependencies ({exc}). {instruction}") from exc


# Both drop-ins deliberately carry this small ImProcess-specific adapter. The
# store installs single Python files in isolation, not a Python package. Share
# only live coordination state on QApplication, not imports or UI internals.
_WORKSPACE_STATE_ATTRIBUTE = "_lisai_improcess_workspace_v1"


def _workspace_state():
    try:
        from qtpy import QtWidgets
    except ImportError:
        return None
    app = QtWidgets.QApplication.instance()
    if app is None:
        return None
    state = getattr(app, _WORKSPACE_STATE_ATTRIBUTE, None)
    if state is None:
        state = {"hosts": {}, "panels": WeakSet()}
        setattr(app, _WORKSPACE_STATE_ATTRIBUTE, state)
    return state


def _refresh_workspace_panels(*_):
    state = _workspace_state()
    if state is not None:
        for panel in tuple(state["panels"]):
            try:
                panel._lisai_refresh_workspace()
            except (RuntimeError, ReferenceError):
                pass  # Qt may already have destroyed a previous dock.


def _register_workspace_panel(panel):
    state = _workspace_state()
    if state is None:
        raise RuntimeError("LISAI GUI requires a QApplication.")
    state["panels"].add(panel)


def _host():
    """One coordinator per plugin and QApplication, including dock reopen."""
    from qtpy import QtWidgets
    state = _workspace_state()
    if state is None:
        raise RuntimeError("LISAI GUI requires a QApplication.")
    if _HOST_KEY not in state["hosts"]:
        state["hosts"][_HOST_KEY] = _make_host(QtWidgets.QApplication.instance())
    return state["hosts"][_HOST_KEY]


def _options_path() -> Path:
    """ImProcess's existing per-user settings location; no LISAI import."""
    from imswitch.improcess.model.folder_preferences import options_file_path

    return Path(options_file_path())


def _read_options(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return value


def load_lisai_workspace_path(*, options_path: str | Path | None = None) -> str | None:
    """Read only ImProcess's saved LISAI workspace; never use LISAI_HOME."""
    path = Path(options_path) if options_path is not None else _options_path()
    try:
        options = _read_options(path)
    except FileNotFoundError:
        return None
    section = options.get("lisai", {})
    if not isinstance(section, dict):
        raise ValueError(f"{path}: 'lisai' must be a JSON object")
    workspace = section.get("workspace")
    if workspace is None or workspace == "":
        return None
    if not isinstance(workspace, str):
        raise ValueError(f"{path}: 'lisai.workspace' must be a directory path string")
    return workspace


def save_lisai_workspace(workspace: str | Path, *, options_path: str | Path | None = None) -> Path:
    """Atomically persist a *previously validated* workspace, preserving other options.

    Refuse to overwrite corrupt/unreadable JSON rather than destroy unrelated
    ImProcess preferences. The Browse handler validates before calling this.
    """
    root = Path(workspace).expanduser().resolve()
    if not root.is_absolute():
        raise ValueError("Workspace must be an absolute path")
    target = Path(options_path) if options_path is not None else _options_path()
    try:
        content = _read_options(target)
    except FileNotFoundError:
        content = {}
    section = content.get("lisai", {})
    if not isinstance(section, dict):
        raise ValueError(f"{target}: 'lisai' must be a JSON object")
    content["lisai"] = {**section, "workspace": str(root)}
    state = _workspace_state() if options_path is None else None
    if state is not None:
        for host in tuple(state["hosts"].values()):
            host.check_workspace_change(root)
    target.parent.mkdir(parents=True, exist_ok=True)
    temp_name = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=target.parent,
            prefix=f".{target.name}.", suffix=".tmp", delete=False,
        ) as handle:
            temp_name = handle.name
            json.dump(content, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
        os.replace(temp_name, target)
    finally:
        if temp_name is not None and os.path.exists(temp_name):
            os.unlink(temp_name)
    if state is not None:
        for host in tuple(state["hosts"].values()):
            host.workspace_changed(root)
        _refresh_workspace_panels()
    return root


def validate_lisai_workspace(workspace):
    _require_lisai()
    from lisai.application.workspace import validate_workspace
    return validate_workspace(workspace)


def create_lisai_workspace(workspace):
    _require_lisai()
    from lisai.application.workspace import create_workspace
    return create_workspace(workspace)


def _select_or_initialize_lisai_workspace(parent, candidate: str | Path) -> Path | None:
    """Select a valid workspace, or explicitly initialize one at a chosen path.

    No settings change occurs if the user declines or initialization fails.
    A nonempty unrelated directory is never initialized. The initializer adds
    missing files but does not replace existing LISAI configuration or models.
    """
    from qtpy import QtWidgets

    requested = Path(str(candidate).strip()).expanduser()
    if not str(candidate).strip() or not requested.is_absolute():
        raise ValueError("Enter an absolute LISAI workspace directory path.")
    root = requested.resolve()
    _require_lisai(gui=True)
    if root.exists() and not root.is_dir():
        raise ValueError(f"The selected path is not a directory: {root}")

    recognizable = (root / "configs" / "workspace.yml").is_file()
    if root.is_dir() and not recognizable and any(root.iterdir()):
        raise ValueError(
            f"{root} is not empty and does not contain a recognizable LISAI "
            "workspace. Select an existing workspace or an empty directory."
        )

    # Fast path: an existing, fully configured workspace is never touched.
    if recognizable:
        try:
            validate_lisai_workspace(root)
        except ValueError as error:
            # A workspace with its identity config but missing inference files
            # can be completed non-destructively by initialize_workspace.
            problem = str(error)
        else:
            save_lisai_workspace(root)
            return root
        action = "Complete"
        prompt = (
            f"This LISAI workspace is not fully ready:\n{root}\n\n"
            f"{problem}\n\n"
            "Complete its missing workspace files? Existing files and models "
            "will not be overwritten."
        )
    else:
        action = "Create"
        prompt = (
            f"No LISAI workspace was found at:\n{root}\n\n"
            "Create a new LISAI workspace here?"
        )
    response = QtWidgets.QMessageBox.question(
        parent, f"{action} LISAI workspace", prompt,
        QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
        QtWidgets.QMessageBox.No,
    )
    if response != QtWidgets.QMessageBox.Yes:
        return None
    create_lisai_workspace(root)
    save_lisai_workspace(root)
    return root


def _choose_lisai_workspace(parent, initial_path: str = "") -> Path | None:
    """One selector for opening an existing workspace or creating a new one.

    The dialog's path is editable because QFileDialog.getExistingDirectory()
    cannot choose a directory that doesn't exist yet. Browse fills that field
    for an existing directory; users can also type a future directory path.
    """
    from qtpy import QtWidgets

    dialog = QtWidgets.QDialog(parent)
    dialog.setWindowTitle("Select LISAI workspace")
    dialog.resize(540, 150)
    layout = QtWidgets.QVBoxLayout(dialog)
    description = QtWidgets.QLabel(
        "Choose an existing LISAI workspace, or enter the path of a new one.", dialog
    )
    description.setWordWrap(True)
    layout.addWidget(description)
    path_row = QtWidgets.QHBoxLayout()
    path_edit = QtWidgets.QLineEdit(dialog)
    path_edit.setPlaceholderText("Absolute LISAI workspace directory")
    path_edit.setText(initial_path or str(Path.home() / "LISAI"))
    browse = QtWidgets.QPushButton("Browse…", dialog)
    path_row.addWidget(path_edit, 1)
    path_row.addWidget(browse)
    layout.addLayout(path_row)

    buttons = QtWidgets.QDialogButtonBox(
        QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel, parent=dialog
    )
    buttons.button(QtWidgets.QDialogButtonBox.Ok).setText("Use workspace")
    layout.addWidget(buttons)
    selected = {"path": None}

    def _browse():
        candidate = Path(path_edit.text().strip()).expanduser()
        while not candidate.is_dir() and candidate != candidate.parent:
            candidate = candidate.parent
        chosen = QtWidgets.QFileDialog.getExistingDirectory(
            dialog, "Select existing LISAI workspace directory", str(candidate)
        )
        if chosen:
            path_edit.setText(chosen)

    def _accept():
        try:
            path = _select_or_initialize_lisai_workspace(dialog, path_edit.text())
        except Exception as error:
            # Keep the chooser open so a mistyped path can be fixed directly.
            QtWidgets.QMessageBox.warning(dialog, "LISAI workspace", str(error))
            return
        if path is None:  # User declined creation/completion; keep chooser open.
            return
        selected["path"] = path
        dialog.accept()

    browse.clicked.connect(_browse)
    buttons.accepted.connect(_accept)
    buttons.rejected.connect(dialog.reject)
    execute = getattr(dialog, "exec", None) or dialog.exec_
    execute()
    return selected["path"]


def _workspace_row(parent, layout):
    from qtpy import QtWidgets
    row = QtWidgets.QHBoxLayout()
    field = QtWidgets.QLineEdit(parent)
    field.setReadOnly(True)
    field.setPlaceholderText("No LISAI workspace selected")
    choose = QtWidgets.QPushButton("Choose…", parent)
    row.addWidget(field, 1)
    row.addWidget(choose)
    layout.addLayout(row)
    status = QtWidgets.QLabel(parent)
    status.setWordWrap(True)
    layout.addWidget(status)

    def select():
        try:
            _choose_lisai_workspace(parent, field.text())
        except Exception as exc:
            status.setText(str(exc))

    choose.clicked.connect(select)
    return field, status


def _make_host(app):
    from qtpy import QtCore, QtWidgets

    class RestoreHost(QtCore.QObject):
        def __init__(self):
            super().__init__(app)
            self.model_dialog = None
            self.model_manager = None
            self.workspace = None
            app.aboutToQuit.connect(self.shutdown)

        def shutdown(self):
            if self.model_manager is not None:
                self.model_manager.shutdown()

        def check_workspace_change(self, root):
            old = load_lisai_workspace_path()
            if old and Path(old).resolve() == root:
                return
            if any(getattr(panel, "_lisai_running", False)
                   for panel in tuple(_workspace_state()["panels"])):
                raise RuntimeError("Finish active inference before changing workspace.")
            if self.model_manager is not None and self.model_manager.is_busy():
                raise RuntimeError("Finish or cancel the model operation before changing workspace.")

        def workspace_changed(self, root):
            if self.workspace is None or self.workspace == root:
                return
            if self.model_dialog is not None:
                self.model_dialog.hide()
                self.model_dialog.deleteLater()
            self.model_dialog = self.model_manager = None
            self.workspace = root

        def show_models(self, settings):
            from lisai.qt.model_manager import ModelManagerWidget
            self.workspace = Path(settings.WORKSPACE_ROOT).resolve()
            if self.model_dialog is None:
                dialog = QtWidgets.QDialog(None)
                dialog.setAttribute(QtCore.Qt.WA_QuitOnClose, False)
                dialog.setWindowTitle("LISAI models")
                dialog.resize(780, 600)
                layout = QtWidgets.QVBoxLayout(dialog)
                self.model_manager = ModelManagerWidget(settings, dialog)
                layout.addWidget(self.model_manager)
                self.model_manager.modelsChanged.connect(_refresh_workspace_panels)
                self.model_manager.backRequested.connect(dialog.hide)
                self.model_dialog = dialog
            self.model_manager.refresh_local()
            self.model_dialog.show()
            self.model_dialog.raise_()

    return RestoreHost()


def load_selected_workspace_settings():
    """Reconstruct current Settings for an operation; never use global CLI selection."""
    _require_lisai()
    try:
        workspace = load_lisai_workspace_path()
    except (OSError, ValueError) as error:
        raise RuntimeError(f"Could not read saved LISAI workspace preference: {error}") from error
    if not workspace:
        raise RuntimeError("No LISAI workspace selected. Use Choose… in LISAI Restore or LISAI Training.")
    return validate_lisai_workspace(workspace)


def get_installed_model_names(settings):
    from lisai.application.catalogs import get_installed_model_names as discover
    return discover(settings)


def list_usable_training_runs(settings):
    from lisai.application.catalogs import list_usable_training_runs as discover
    return discover(settings)


def _tiling_policy(value) -> str | int | None:
    """None means do not override the bundled model's tiling policy."""
    if value is None:
        return None
    text = str(value).strip().lower()
    if text in ("", "model settings"):
        return None
    if text == "auto":
        return "auto"
    if text in ("off", "none"):
        return "off"
    try:
        size = int(text)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid tiling size {value!r}; choose model settings, auto, off or an integer.") from exc
    if size <= 0:
        raise ValueError(f"tiling_size must be positive, 'auto', 'off' or model settings; got {value!r}")
    return size


def _prepare_input(result: ProcessingResult) -> tuple[np.ndarray, list[int]]:
    """Accept YX or explicitly labelled TYX only; never silently select Z/channels."""
    data = np.asarray(result.data)
    if data.ndim == 2:
        labels = list(getattr(result, "axis_labels", None) or [])
        if labels and labels != ["Y", "X"]:
            raise ValueError(f"LISAI expects YX axes for 2D images; received {labels!r}.")
        return np.asarray(data, dtype=np.float32).copy(), [0, 1]
    if data.ndim == 3:
        labels = list(getattr(result, "axis_labels", None) or [])
        if labels != ["T", "Y", "X"]:
            raise ValueError(
                f"LISAI 3D inputs must explicitly use TYX axis labels, not {labels!r}. "
                "A ZYX stack is not a timelapse; select a genuine TYX result."
            )
        return np.asarray(data, dtype=np.float32).copy(), [0, 1, 2]
    raise ValueError(
        f"LISAI restore currently accepts YX and TYX images, got shape {data.shape}. "
        "TZYX, channelled and higher-dimensional results are not yet supported by ImProcess."
    )


def _output_axes(result, kept_axes, input_shape, prediction, factor: int):
    """Use model's spatial factor and require a compatible *actual* output grid."""
    if factor < 1:
        raise ValueError(f"Invalid model upsampling factor {factor}.")
    expected_shape = tuple(d * factor for d in input_shape[-2:])
    if tuple(prediction.shape[-2:]) != expected_shape:
        raise ValueError(
            f"LISAI returned spatial shape {prediction.shape[-2:]}, but the model's "
            f"upsampling factor {factor} predicts {expected_shape}. "
            "Crop/downsampling or an unexpected model output changed the pixel grid; "
            "this ImProcess plugin cannot safely calibrate it yet."
        )
    if prediction.ndim != len(kept_axes):
        raise ValueError(
            f"LISAI returned {prediction.ndim} dimensions for an input with "
            f"{len(kept_axes)} dimensions; refusing to invent output axes."
        )
    source_ndim = np.asarray(result.data).ndim
    labels = list(getattr(result, "axis_labels", None) or [])
    scales = list(getattr(result, "axis_scales", None) or [])
    if len(labels) != source_ndim:
        labels = ["Y", "X"] if source_ndim == 2 else ["T", "Y", "X"]
    if len(scales) != source_ndim:
        scales = [1.0] * source_ndim
    out_labels = [labels[axis] for axis in kept_axes]
    out_scales = [float(scales[axis]) for axis in kept_axes]
    out_scales[-2] /= factor
    out_scales[-1] /= factor
    return out_labels, out_scales


def _make_overrides(params: dict, *, is_hdn: bool = True):
    """Only explicitly selected controls override the model's inference YAML."""
    from lisai import ApplyOverrides, ApplyInputOverrides, ApplyInferenceOverrides, InputNormalization

    inference: dict = {}
    tiling = _tiling_policy(params["tiling_size"])
    if tiling is not None:
        inference["tiling_size"] = tiling
    crop = int(params["crop_size"] or 0)
    if crop < 0:
        raise ValueError("crop_size must be nonnegative.")
    if crop:
        # The existing keep_original_shape=True policy is expected to reconstruct
        # the full image grid. _output_axes additionally verifies the result.
        inference["crop_size"] = crop
    edge = str(params["temporal_edge_mode"] or "").strip()
    if edge:
        if edge not in {"drop", "black_output", "black_input"}:
            raise ValueError(f"Unsupported temporal_edge_mode: {edge!r}")
        inference["temporal_edge_mode"] = edge
    samples = params.get("hdn_num_samples", 0)
    if isinstance(samples, bool) or int(samples or 0) < 0:
        raise ValueError("HDN sample count must be 'Model settings' (0) or a positive integer.")
    samples = int(samples or 0)
    if samples:
        if not is_hdn:
            raise ValueError("Monte Carlo samples can only be overridden for HDN models.")
        inference["lvae_num_samples"] = samples
    mode = str(params["normalization_mode"] or "").strip()
    inp: dict = {}
    if mode:
        if mode not in {"training", "image", "manual"}:
            raise ValueError(f"Unsupported normalization_mode: {mode!r}")
        values = {"mode": mode}
        if mode == "manual":
            values.update(gain=float(params["manual_gain"]), offset=float(params["manual_offset"]))
        inp["normalization"] = InputNormalization.model_validate(values)
    from lisai.config.models.inference import CheckpointOverrides
    checkpoint = {}
    if params.get("model_source", "installed") == "run":
        selector = str(params.get("checkpoint_selector") or "best")
        if selector not in {"best", "last"}:
            raise ValueError("Run checkpoint selector must be 'best' or 'last'.")
        checkpoint = {"checkpoint": CheckpointOverrides(best_or_last=selector)}
    return ApplyOverrides(
        **({"input": ApplyInputOverrides(**inp)} if inp else {}),
        **({"inference": ApplyInferenceOverrides(**inference)} if inference else {}),
        **checkpoint,
    )


def _hdn_performance(params: dict, *, is_hdn: bool):
    """Use P2's public typed options, never private LVAE/planner internals."""
    from lisai import HDNPerformanceOptions

    mode = str(params.get("hdn_performance_mode", "auto"))
    precision = str(params.get("hdn_precision", "auto"))
    batch = params.get("hdn_batch_size", 0)
    if mode not in {"auto", "legacy"}:
        raise ValueError(f"Unknown HDN performance mode: {mode!r}")
    if precision not in {"auto", "fp16", "fp32"}:
        raise ValueError(f"Unknown HDN precision: {precision!r}")
    if isinstance(batch, bool) or int(batch or 0) < 0:
        raise ValueError("HDN experimental batch size must be positive (legacy 0 means 1).")
    batch = int(batch or 0)
    if not is_hdn:
        # Fresh widgets carry Auto defaults even for non-HDN models. Old
        # workflows may also carry a migrated legacy mode: both are inert.
        # Reject authored numeric/precision HDN changes in headless workflows.
        if int(params.get("hdn_num_samples", 0) or 0) or precision != "auto" or batch > 1:
            raise ValueError("HDN performance controls do not apply to this non-HDN model.")
        return None
    if mode == "legacy":
        # Pin behavior even if the model's inference YAML now opts into Auto.
        # Merely omitting performance would allow newer YAML to change replay.
        return HDNPerformanceOptions(precision="fp32", sample_batch_size=1)
    return HDNPerformanceOptions(
        precision=precision, sample_batch_size=batch if batch else 1,
    )


def _gpu_memory_dict(stats) -> dict | None:
    """Serialize LISAI's optional CUDA measurements for TIFF/HDF5 metadata."""
    if stats is None:
        return None
    if isinstance(stats, dict):
        return dict(stats)
    if not is_dataclass(stats):
        raise TypeError(f"Unexpected LISAI GPU diagnostic type: {type(stats).__name__}")
    result = asdict(stats)
    result["additional_peak_allocated_bytes"] = max(
        0, int(result["peak_allocated_bytes"]) - int(result["allocated_before_bytes"])
    )
    result["reusable_cache_before_bytes"] = max(
        0, int(result["reserved_before_bytes"]) - int(result["allocated_before_bytes"])
    )
    return result


def _format_gib(byte_count: int) -> str:
    return f"{int(byte_count) / (1024 ** 3):.2f} GiB"


def _last_run_memory_text(results) -> tuple[str, str]:
    """Peak is max across *independent* inputs, never a sum of peaks.

    The full per-input diagnostic detail is returned as a tooltip (JSON).
    CPU predictions report N/A. Multiple CUDA devices are distinguished in
    the tooltip; the visible maximum is a comparison, not an aggregate pool.
    """
    records = []
    for result in results:
        report = _gpu_memory_dict(getattr(result, "gpu_memory", None))
        if report is not None:
            records.append({"input": str(getattr(result, "name", "result")), **report})
    if not records:
        return "GPU memory: N/A (CPU or unavailable)", (
            "GPU measurement is captured for CUDA inference only."
        )
    peak = max(int(record["peak_allocated_bytes"]) for record in records)
    added = max(int(record.get("additional_peak_allocated_bytes", max(
        0, int(record["peak_allocated_bytes"]) - int(record["allocated_before_bytes"])
    ))) for record in records)
    reserved_after = max(int(record["reserved_after_bytes"]) for record in records)
    text = (f"Peak allocated {_format_gib(peak)} · additional {_format_gib(added)} "
            f"· reserved after {_format_gib(reserved_after)}")
    if len(records) > 1:
        text += f" · max of {len(records)} CUDA predictions"
    return text, json.dumps(records, indent=2, sort_keys=True)


def _inference_plan_dict(plan) -> dict | None:
    """Return portable, JSON-safe metadata without depending on engine objects."""
    if plan is None:
        return None
    if not is_dataclass(plan):
        raise TypeError(f"Unexpected LISAI inference plan type: {type(plan).__name__}")
    data = asdict(plan)
    data["effective_input_shape"] = list(data["effective_input_shape"])
    return data


def _hdn_plan_summary(plan) -> str:
    if plan is None:
        return ""
    tiling = str(plan.tiling_size) if plan.tiling_size is not None else "off"
    return (f"HDN: {plan.requested_samples} samples · {plan.precision.upper()} "
            f"· batch {plan.sample_batch_size} · tiling {tiling}")


def _oom_retry_candidates(snapshot, failures) -> tuple[list, object | None]:
    """Find only failed inputs from the *submitted* selection, with one common retry.

    Pure helper: no Qt and no retry side effects. Non-OOM failures are excluded;
    succeeded inputs cannot enter the retry list. Reject differing OOM advice.
    """
    if snapshot is None:
        return [], None
    from lisai import HDNOutOfMemoryError

    submitted_inputs, _params, _workspace = snapshot
    allowed = {id(item) for item in submitted_inputs}
    retry_inputs = []
    suggestion = None
    attempted_key = None
    for input_result, failure in failures:
        error = getattr(failure, "exception", None)
        if not isinstance(error, HDNOutOfMemoryError) or id(input_result) not in allowed:
            continue
        proposed = (error.suggested_performance if error.suggested_performance is not None
                    else getattr(error, "suggested_tiling_size", None))
        if proposed is None:
            continue
        plan = error.requested_plan
        key = (plan.device, plan.precision, plan.sample_batch_size,
               plan.tiling_size, plan.requested_samples)
        if suggestion is None:
            suggestion, attempted_key = proposed, key
        elif suggestion != proposed or attempted_key != key:
            return [], None  # Different attempted settings need separate choices.
        if all(id(input_result) != id(other) for other in retry_inputs):
            retry_inputs.append(input_result)
    return retry_inputs, suggestion


def _last_run_timing_text(results, failures=(), *, fallback_seconds=None) -> str:
    """Summarize one submitted ImProcess run, using actual per-result timings.

    The stack-inference time is CUDA-synchronized inside LISAI. Total is the
    time in this plugin's apply(), including checkpoint loading and preparation.
    Independent inference executions are summed; an additional HDN sample
    artifact is excluded because it was created by the same inference run.
    Missing timing metadata is never silently treated as zero.
    """
    count = len(results)
    failed = len(failures)
    if not count:
        suffix = f" ({failed} failed)" if failed else ""
        if fallback_seconds is None:
            return f"No completed predictions{suffix}"
        return f"Run {fallback_seconds:.2f} s · no completed predictions{suffix}"

    predictions = [result for result in results
                   if not getattr(result, "is_hdn_samples", False)]
    infer = [getattr(result, "inference_seconds", None) for result in predictions]
    totals = [getattr(result, "total_seconds", None) for result in predictions]
    inference_text = (f"inference {sum(infer):.2f} s"
                      if all(value is not None for value in infer) else "inference time unavailable")
    total_text = (f"total {sum(totals):.2f} s"
                  if all(value is not None for value in totals) else "total time unavailable")
    suffix = f" · {count} results" if count != 1 else ""
    if failed:
        suffix += f" · {failed} failed"

    plans = [getattr(result, "inference_plan", None) for result in predictions]
    if plans and all(plan == plans[0] for plan in plans) and plans[0] is not None:
        plan = plans[0]
        suffix += (f" · {plan['requested_samples']} samples"
                   f" · batch {plan['sample_batch_size']} · {plan['precision'].upper()}")
    return f"{inference_text} · {total_text}{suffix}"


class LisaiRestoredResult(ProcessingResult):
    """Image result retaining the model and per-frame LISAI provenance."""

    supported_formats = ("tiff", "hdf5")

    def __init__(
        self, name, data, axis_labels, *, model_name, upsampling_factor=1,
        source_frame_indices=(0,), black_output_indices=(), workspace="",
        normalization_choice="", temporal_choice="", model_source="installed",
        run_id="", checkpoint_selector="", inference_plan=None,
        inference_seconds=None, total_seconds=None, gpu_memory=None, **kwargs,
    ):
        super().__init__(name, data, axis_labels, **kwargs)
        self.inference_plan = _inference_plan_dict(inference_plan)
        self.inference_seconds = (float(inference_seconds) if inference_seconds is not None else None)
        self.total_seconds = (float(total_seconds) if total_seconds is not None else None)
        self.gpu_memory = _gpu_memory_dict(gpu_memory)
        self.model_name = str(model_name)
        self.model_source = str(model_source)
        self.run_id = str(run_id or "")
        self.checkpoint_selector = str(checkpoint_selector or "")
        self.upsampling_factor = int(upsampling_factor)
        self.source_frame_indices = tuple(int(i) for i in source_frame_indices)
        self.black_output_indices = tuple(int(i) for i in black_output_indices)
        self.workspace = str(workspace)
        self.normalization_choice = str(normalization_choice or "model settings")
        self.temporal_choice = str(temporal_choice or "model settings")
        self.edge_frames_dropped = self.source_frame_indices[0] if (
            len(self.source_frame_indices) > 1 and
            self.source_frame_indices[0] > 0
        ) else 0

    def _extra(self) -> dict:
        metadata = {
            "lisai_model_name": self.model_name,
            "lisai_model_source": self.model_source,
            "lisai_run_id": self.run_id,
            "lisai_checkpoint_selector": self.checkpoint_selector,
            "lisai_upsampling_factor": self.upsampling_factor,
            "lisai_edge_frames_dropped": self.edge_frames_dropped,
            "lisai_source_frame_indices": list(self.source_frame_indices),
            "lisai_black_output_indices": list(self.black_output_indices),
            "lisai_workspace": self.workspace,
            "lisai_input_normalization_choice": self.normalization_choice,
            "lisai_temporal_edge_choice": self.temporal_choice,
        }
        if self.inference_seconds is not None:
            metadata["lisai_inference_seconds"] = self.inference_seconds
        if self.total_seconds is not None:
            metadata["lisai_total_seconds"] = self.total_seconds
        if self.gpu_memory is not None:
            metadata["lisai_gpu_memory_json"] = json.dumps(self.gpu_memory, sort_keys=True)
            metadata["lisai_gpu_peak_allocated_bytes"] = int(
                self.gpu_memory["peak_allocated_bytes"])
            metadata["lisai_gpu_additional_peak_allocated_bytes"] = int(
                self.gpu_memory["additional_peak_allocated_bytes"])
            metadata["lisai_gpu_reserved_after_bytes"] = int(
                self.gpu_memory["reserved_after_bytes"])
        if self.inference_plan is not None:
            # String-encoded dict works as TIFF metadata and HDF5 attribute.
            metadata["lisai_inference_plan_json"] = json.dumps(
                self.inference_plan, sort_keys=True,
            )
        return metadata

    def write_files(self, plan, document) -> None:
        if plan.fmt == "tiff":
            from imswitch.improcess.model.result_io import save_image_result

            save_image_result(self, plan.primary, "tiff", extra=self._extra(), document=document)
        elif plan.fmt == "hdf5":
            import h5py
            from imswitch.improcess.model.save_protocol import embed_hdf5

            with h5py.File(str(plan.primary), "w") as f:
                f.create_dataset(
                    getattr(self, "_dataset_name", "prediction"),
                    data=np.asarray(self.data, dtype=np.float32), compression="gzip"
                )
                f.attrs["axis_labels"] = "".join(self.axis_labels)
                f.attrs["axis_scales"] = np.asarray(self.axis_scales, dtype=float)
                f.attrs["scale_unit"] = self.scale_unit
                for key, value in self._extra().items():
                    if key in ("lisai_source_frame_indices", "lisai_black_output_indices"):
                        value = np.asarray(value, dtype=np.int64)
                    f.attrs[key] = value
                embed_hdf5(f, document)
        else:
            raise ValueError(f"LisaiRestoredResult supports TIFF or HDF5, got {plan.fmt!r}")


class LisaiHDNSamplesResult(LisaiRestoredResult):
    """Named stochastic draws as a separate, saveable S-first HDF5 result.

    HDF5 preserves the otherwise non-standard S axis. TIFF is intentionally
    unsupported rather than silently relabeling sample index as time/channel.
    """

    supported_formats = ("hdf5",)
    is_hdn_samples = True
    _dataset_name = "hdn_samples"

    def _extra(self) -> dict:
        values = super()._extra()
        values["lisai_result_type"] = "hdn_samples"
        values["lisai_sample_count"] = int(self.data.shape[0])
        return values

    def write_files(self, plan, document) -> None:
        if plan.fmt != "hdf5":
            raise ValueError("HDN sample stacks require HDF5 export to retain the S axis.")
        super().write_files(plan, document)


class LisaiRestoreProcessor(Processor):
    name = "LISAI restore"
    id = "lisai.restore"
    category = "Restoration"
    kinds = ("image",)
    # Never claim exact ROI/grid identity: upsampling or inherited crop can change it.
    preserves_grid = False
    params_version = 6
    reports_progress = True
    cooperative_cancel_only = True
    default_params_volatile = ("model_name", "run_id")

    @classmethod
    def default_params(cls) -> dict:
        return {
            "model_name": "", "model_source": "installed", "run_id": "",
            "checkpoint_selector": "best", "tiling_size": "off", "crop_size": 0,
            "normalization_mode": "image", "manual_gain": 1.0, "manual_offset": 0.0,
            "temporal_edge_mode": "",
            "hdn_num_samples": 0,           # 0 -> use model settings
            "publish_hdn_samples": False,  # opt-in: large S-first output
            "hdn_performance_mode": "auto",  # FP16 on supported CUDA; batch 1
            "hdn_precision": "auto",
            "hdn_batch_size": 1,            # experimental batching is opt-in
        }

    def migrate_params(self, encoded: dict | None, from_version: int) -> dict:
        values = dict(encoded or {})
        if from_version > self.params_version or from_version < 1:
            raise ValueError(f"Unsupported LISAI restore parameter version {from_version}.")
        if from_version == 1:
            has_old_pad = "pad_edges" in values
            old_pad = values.pop("pad_edges", False)
            if has_old_pad and not isinstance(old_pad, bool):
                raise ValueError("Legacy pad_edges must be a boolean.")
            if has_old_pad and "temporal_edge_mode" in values:
                raise ValueError("Specify either legacy pad_edges or temporal_edge_mode, not both.")
            values.setdefault("temporal_edge_mode", "black_input" if old_pad else "drop")
            values.setdefault("normalization_mode", "")
            values.setdefault("manual_gain", 1.0)
            values.setdefault("manual_offset", 0.0)
            # V1 auto always overrode the model. Preserve that choice for replay.
        if from_version <= 2:
            values.setdefault("model_source", "installed")
            values.setdefault("run_id", "")
            values.setdefault("checkpoint_selector", "best")
        if from_version <= 3:
            # Old saved workflows were FP32/batch-1. Preserve reproducibility,
            # while brand-new runs explicitly use the new automatic planner.
            values.setdefault("hdn_num_samples", 0)
            values.setdefault("hdn_performance_mode", "legacy")
            values.setdefault("hdn_precision", "auto")
            values.setdefault("hdn_batch_size", 0)
        if from_version <= 4:
            # Prior versions defaulted to model normalization. A missing key
            # in an old serialized workflow must not acquire the new Image
            # normalization default during migration.
            values.setdefault("normalization_mode", "")
            # Historical blank tiling policy is inherited/model settings; do
            # not substitute today's new-run Off default for saved workflows.
            values.setdefault("tiling_size", "")
            # The retired automatic batch selector is now the safe batch-1 alias.
            if values.get("hdn_batch_size") == 0:
                values["hdn_batch_size"] = 1
        if from_version <= 5:
            values.setdefault("publish_hdn_samples", False)
        return values

    @property
    def applies_to(self):
        def _gate(result) -> bool:
            ndim = getattr(result.data, "ndim", None)
            if ndim == 2:
                labels = list(getattr(result, "axis_labels", None) or [])
                return not labels or labels == ["Y", "X"]
            return ndim == 3 and list(getattr(result, "axis_labels", None) or []) == ["T", "Y", "X"]
        return _gate

    def make_param_widget(self, parent):
        from qtpy import QtCore, QtWidgets

        defaults = self.default_params()
        widget = QtWidgets.QWidget(parent)
        outer = QtWidgets.QVBoxLayout(widget)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QtWidgets.QScrollArea(widget)
        scroll.setWidgetResizable(True)
        outer.addWidget(scroll)
        content = QtWidgets.QWidget(scroll)
        scroll.setWidget(content)
        root = QtWidgets.QVBoxLayout(content)
        root.setContentsMargins(4, 4, 4, 4)
        root.setSpacing(6)
        # Workspace selection belongs to ImProcess. The shared disclosure is
        # optional here so a missing LISAI installation still shows a status.
        try:
            _require_lisai(gui=True)
            from lisai.qt.compact_section import CompactSection
        except (ImportError, RuntimeError):
            workspace_section = None
            workspace_edit, status_label = _workspace_row(content, root)
        else:
            workspace_section = CompactSection("Workspace", parent=content,
                                               expanded=True, independent=True)
            root.addWidget(workspace_section)
            workspace_edit, status_label = _workspace_row(
                workspace_section.content, workspace_section.content_layout)
        controls_layout = QtWidgets.QVBoxLayout()
        root.addLayout(controls_layout)
        root.addStretch(1)
        state = {"controls": None, "workspace": None, "values": defaults.copy()}
        widget._lisai_running = False

        def _workspace_status(message, ready=False):
            status_label.setText(message)
            if workspace_section is not None:
                workspace_section.set_summary("Ready" if ready else "Not ready")

        def _diagnostics(**kwargs):
            controls = state["controls"]
            if controls is not None:
                controls.set_diagnostics(**kwargs)

        def _get_values():
            if state["controls"] is None:
                return dict(state["values"])
            return state["controls"].get_values()

        def _set_values(values):
            state["values"].update(values)
            if state["controls"] is not None:
                state["controls"].set_values(values)

        def _manage_models():
            try:
                _host().show_models(load_selected_workspace_settings())
            except Exception as exc:
                status_label.setText(str(exc))

        def _reload_models(*, preferred_run_id=None):
            try:
                saved = load_lisai_workspace_path()
                workspace_edit.setText(saved or "")
                _require_lisai(gui=True)
                settings = load_selected_workspace_settings()
                from lisai.qt.inference import InferenceControlsWidget
                key = str(settings.WORKSPACE_ROOT)
                if state["controls"] is None:
                    controls = InferenceControlsWidget(settings, content)
                    state.update(controls=controls, workspace=key)
                    controls_layout.addWidget(controls)
                    controls.manageModelsRequested.connect(_manage_models)
                    controls.set_values(state["values"])
                elif key != state["workspace"]:
                    state["controls"].set_settings(settings)
                    state["workspace"] = key
                else:
                    state["controls"].refresh_catalog()
                state["controls"].setEnabled(True)
                _workspace_status("Workspace ready", ready=True)
            except Exception as exc:
                _workspace_status(f"LISAI workspace unavailable: {exc}")
                if state["controls"] is not None:
                    state["controls"].setEnabled(False)

        widget.get_values = _get_values
        widget.set_values = _set_values
        widget._lisai_refresh_workspace = _reload_models
        _register_workspace_panel(widget)
        _host()
        _reload_models()

        # Capture *submitted* inputs and params, not whatever happens to be
        # selected when a long-running GPU job finishes. The widget connects
        # before the controller connects its runner to sigRunRequested.
        submitted = None
        running = None
        run_started = None
        panel_ref = ref(parent)

        def _workspace_key():
            try:
                saved = load_lisai_workspace_path()
                return str(Path(saved).expanduser().resolve()) if saved else None
            except (OSError, ValueError):
                return None

        def _capture_run(inputs, submitted_params):
            nonlocal submitted
            items = tuple(inputs) if isinstance(inputs, (tuple, list)) else (inputs,)
            submitted = (items, dict(submitted_params), _workspace_key())

        def _before_run():
            nonlocal submitted, running, run_started
            running, submitted = submitted, None
            run_started = perf_counter()
            widget._lisai_running = True
            if state["controls"] is not None:
                state["controls"].set_running(True)
            # A direct controller invocation cannot reliably be matched to
            # the GUI's input selection; it remains headless/no retry prompt.

        def _after_run(results, failures):
            nonlocal running, run_started
            widget._lisai_running = False
            snapshot, running = running, None
            elapsed = perf_counter() - run_started if run_started is not None else None
            run_started = None
            if state["controls"] is not None:
                state["controls"].set_running(False)
            mem_text, mem_details = _last_run_memory_text(results)
            _diagnostics(timing=_last_run_timing_text(results, failures, fallback_seconds=elapsed),
                         memory=mem_text, memory_details=mem_details)
            for output in results:
                if getattr(output, "inference_plan", None):
                    plan = output.inference_plan
                    tiling = plan["tiling_size"] if plan["tiling_size"] is not None else "off"
                    _diagnostics(plan=(
                        f"HDN: {plan['requested_samples']} samples · {plan['precision'].upper()} "
                        f"· batch {plan['sample_batch_size']} · tiling {tiling}"
                    ), plan_details=json.dumps(plan, indent=2))
                    break
            if not snapshot or not failures:
                return
            failed_inputs, proposed = _oom_retry_candidates(snapshot, failures)
            if not failed_inputs or proposed is None:
                return
            panel = panel_ref()
            if panel is None:
                return
            try:
                if not panel.isVisible() or not widget.isVisible():
                    return  # Workflow/headless/closed panel: report failure only.
            except RuntimeError:
                return  # The Qt C++ object has already been destroyed.
            original_inputs, original_params, original_workspace = snapshot
            if _workspace_key() != original_workspace:
                _diagnostics(plan=
                    "HDN OOM: workspace changed during inference; retry cancelled."
                )
                return
            # Retrieve the original typed exception for the attempted settings.
            from lisai import HDNOutOfMemoryError
            error = next((getattr(f, "exception", None) for inp, f in failures
                          if any(inp is item for item in failed_inputs)
                          and isinstance(getattr(f, "exception", None), HDNOutOfMemoryError)), None)
            if error is None:
                return
            attempted = error.requested_plan
            chosen_model = (original_params.get("model_name")
                            if original_params.get("model_source") == "installed"
                            else original_params.get("run_id"))
            names = ", ".join(str(getattr(item, "name", "input")) for item in failed_inputs)
            if len(names) > 140:
                names = names[:137] + "…"
            tiling = str(attempted.tiling_size) if attempted.tiling_size is not None else "off"
            from qtpy import QtCore
            message = QtWidgets.QMessageBox(panel)
            message.setIcon(QtWidgets.QMessageBox.Warning)
            message.setWindowTitle("LISAI HDN: GPU out of memory")
            message.setText("HDN inference ran out of GPU memory.")
            if isinstance(proposed, int):
                change_text = f"tiling {proposed} px"
                advice = (f"Suggested retry: tiling {proposed} px (from {tiling}). "
                          "Smaller tiles increase processing time and can introduce "
                          "border artifacts.\n")
            else:
                change_text = f"experimental batch {proposed.sample_batch_size}"
                advice = (f"Suggested retry: batch {proposed.sample_batch_size} "
                          f"(from {attempted.sample_batch_size}); other settings unchanged.\n")
            message.setInformativeText(
                f"Failed inputs: {names}\n"
                f"Model/run: {chosen_model}\n"
                f"Attempted: {attempted.requested_samples} samples, "
                f"{attempted.precision.upper()}, batch {attempted.sample_batch_size}, tiling {tiling}.\n"
                f"{advice}\n"
                "Only failed inputs will be retried with the original submitted "
                "model, image and remaining settings. Success is not guaranteed."
            )
            message.setStandardButtons(QtWidgets.QMessageBox.Cancel)
            retry_button = message.addButton(
                f"Retry with {change_text}",
                QtWidgets.QMessageBox.AcceptRole,
            )
            message.exec() if hasattr(message, "exec") else message.exec_()
            if message.clickedButton() is not retry_button:
                return
            retry_params = dict(original_params)
            updates = ({"tiling_size": str(proposed)} if isinstance(proposed, int) else {
                "hdn_performance_mode": "auto", "hdn_precision": proposed.precision,
                "hdn_batch_size": int(proposed.sample_batch_size),
            })
            retry_params.update(updates)
            # Don't overwrite a new model selection while inference was running.
            current = widget.get_values()
            keys = ("model_source", "model_name", "run_id", "checkpoint_selector")
            if all(current.get(key) == original_params.get(key) for key in keys):
                _set_values(updates)
            _diagnostics(plan=
                f"HDN OOM: confirmed retry with {change_text} "
                f"for {len(failed_inputs)} failed input(s)."
            )
            exact_failed = tuple(failed_inputs)

            def _queue_confirmed_retry():
                current_panel = panel_ref()
                if current_panel is None:
                    return
                try:
                    if not current_panel.isVisible() or current_panel.isRunning():
                        return
                    if _workspace_key() != original_workspace:
                        return
                    current_panel.sigRunRequested.emit(list(exact_failed), retry_params)
                except RuntimeError:
                    return

            # after_run executes before the controller publishes partial
            # successes. Queuing avoids recursive apply and duplicate outputs.
            QtCore.QTimer.singleShot(0, _queue_confirmed_retry)

        widget.before_run = _before_run
        widget.after_run = _after_run
        if hasattr(parent, "sigRunRequested"):
            parent.sigRunRequested.connect(_capture_run)
        return widget

    def apply(self, result, params):
        started = perf_counter()
        authored = dict(params or {})
        if "pad_edges" in authored:
            # Also honor direct calls that bypass ImProcess's workflow decoder.
            authored = self.migrate_params(authored, 1)
        elif authored and not any(key in authored for key in (
            "hdn_num_samples", "publish_hdn_samples", "hdn_performance_mode", "hdn_precision", "hdn_batch_size",
        )):
            # Direct legacy callers may bypass ImProcess's versioned decoder.
            authored = self.migrate_params(authored, 3)
        params = {**self.default_params(), **authored}
        settings = load_selected_workspace_settings()
        source = str(params.get("model_source", "installed"))
        if source not in {"installed", "run"}:
            raise ValueError(f"Unknown LISAI model source: {source!r}")
        from lisai import predict, RunRef
        from lisai.infra.paths import Paths
        if source == "installed":
            model_name = str(params["model_name"]).strip()
            if not model_name:
                raise ValueError("Choose an installed LISAI model first.")
            if model_name not in get_installed_model_names(settings):
                raise ValueError(f"LISAI model {model_name!r} is not installed in the selected workspace.")
            from lisai.promoted_models.package import load_promoted_model
            saved_run = load_promoted_model(model_name, paths=Paths(settings)).saved_run
            model_ref = model_name
            run_id = ""
            checkpoint_selector = ""
        else:
            run_id = str(params.get("run_id") or "").strip().upper()
            if not run_id:
                raise ValueError("Choose a completed LISAI training run first.")
            candidates = [run for run in list_usable_training_runs(settings)
                          if run["run_id"] == run_id]
            if len(candidates) != 1:
                raise ValueError(f"Training run {run_id!r} is not available in this workspace.")
            checkpoint_selector = str(params.get("checkpoint_selector") or "best")
            if not candidates[0]["checkpoints"].get(checkpoint_selector):
                raise FileNotFoundError(f"Run {run_id} has no {checkpoint_selector!r} checkpoint.")
            from lisai.evaluation.saved_run import load_saved_run
            saved_run = load_saved_run(candidates[0]["run_dir"], paths=Paths(settings))
            model_ref = RunRef(run_id=run_id)
            model_name = ""
        stack, kept_axes = _prepare_input(result)
        context_length = saved_run.context_length
        if context_length is not None:
            frame_count = stack.shape[0] if stack.ndim == 3 else 1
            if frame_count < context_length:
                raise ValueError(
                    f"Model requires at least {context_length} input frames, but received {frame_count}."
                )
        is_hdn = bool(saved_run.is_lvae)
        publish_samples = bool(params.get("publish_hdn_samples", False))
        if publish_samples and not is_hdn:
            raise ValueError("Individual HDN samples are only available for HDN models.")
        overrides = _make_overrides(params, is_hdn=is_hdn)
        performance = _hdn_performance(params, is_hdn=is_hdn)
        # ImProcess owns the worker thread and its Cancel token. No Qt
        # dependency is introduced into LISAI; callback delivery is queued to
        # the generic result-processor panel by ProcessorRunner.
        from imswitch.imcommon.model import checkpoint
        from imswitch.improcess.processors.execution import report_progress
        prediction_result = predict(
            model_ref, stack, settings=settings,
            overrides=overrides, performance=performance,
            device="auto", return_info=True, measure_gpu_memory=True,
            return_samples=publish_samples,
            on_progress=report_progress, cancel_check=checkpoint,
        )
        if publish_samples:
            prediction, samples, info = (
                prediction_result.prediction, prediction_result.samples,
                prediction_result.info,
            )
        else:
            prediction, info = prediction_result
            samples = None
        prediction = np.asarray(prediction)
        factor = int(saved_run.upsampling_factor)
        labels, scales = _output_axes(result, kept_axes, stack.shape, prediction, factor)
        if prediction.ndim == 3:
            if len(info.source_frame_indices) != prediction.shape[0]:
                raise ValueError("LISAI frame-alignment metadata does not match predicted time axis.")
            if any(i < 0 or i >= stack.shape[0] for i in info.source_frame_indices):
                raise ValueError("LISAI returned source frame indices outside the input time axis.")
            if any(i < 0 or i >= prediction.shape[0] for i in info.black_output_indices):
                raise ValueError("LISAI returned invalid black output indices.")
        elif tuple(info.source_frame_indices) != (0,) or info.black_output_indices:
            raise ValueError("LISAI single-frame prediction returned unexpected temporal metadata.")
        restored = LisaiRestoredResult(
            name=f"{result.name}_lisai",
            data=prediction, axis_labels=labels, axis_scales=scales,
            scale_unit=result.scale_unit, model_name=model_name,
            model_source=source, run_id=run_id, checkpoint_selector=checkpoint_selector,
            upsampling_factor=factor,
            source_frame_indices=info.source_frame_indices,
            black_output_indices=info.black_output_indices,
            workspace=str(settings.WORKSPACE_ROOT),
            normalization_choice=params["normalization_mode"],
            temporal_choice=params["temporal_edge_mode"],
            inference_plan=info.inference_plan,
            inference_seconds=getattr(info, "inference_seconds", None),
            total_seconds=perf_counter() - started,
            gpu_memory=getattr(info, "gpu_memory", None),
        )
        if samples is None:
            return restored
        samples = np.asarray(samples, dtype=np.float32)
        if samples.ndim != prediction.ndim + 1 or samples.shape[1:] != prediction.shape:
            raise ValueError(
                f"HDN sample axes {samples.shape} do not match prediction {prediction.shape}."
            )
        sample_result = LisaiHDNSamplesResult(
            name=f"{result.name}_lisai_hdn_samples",
            data=samples,
            axis_labels=["S", *labels],
            axis_scales=[1.0, *scales],
            scale_unit=result.scale_unit, model_name=model_name,
            model_source=source, run_id=run_id,
            checkpoint_selector=checkpoint_selector,
            upsampling_factor=factor,
            source_frame_indices=info.source_frame_indices,
            black_output_indices=info.black_output_indices,
            workspace=str(settings.WORKSPACE_ROOT),
            normalization_choice=params["normalization_mode"],
            temporal_choice=params["temporal_edge_mode"],
            # One inference execution produces both results: metrics belong to
            # the MMSE result only, so the GUI does not double-count them.
        )
        from imswitch.improcess.processors.base import ProcessorOutput
        return ProcessorOutput([restored, sample_result], keys=["prediction", "hdn_samples"])
