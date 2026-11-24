# OV-5 — ImSwitch-style standalone theme

This patch is designed **directly for OV-5**, with no OV-6 dependency. It is a
visual change only: the two overview workflows, Jobs, scientific forms,
training/inference execution, submission snapshots and result handoff remain
unchanged.

## Design origin and ownership

- The standalone app installs `qdarkstyle` at startup, following ImSwitch2's
  `imswitch/imcommon/view/guitools/stylesheet.py` + `imcommon/applaunch.py`.
- In Training, collapsed Data/Configuration sections are compact disclosure
  rows with the current selection; expanded sections use a **native `QGroupBox`**.
  This follows the interaction of the MoNaLISA ImProcess `CompactSection` at
  `imswitch/improcess/reconstructors/monalisa/collapsible_section.py`.
- The LISAI section is a small independent implementation, not an ImSwitch
  import. All child Qt widgets stay alive when a section is collapsed. The
  overview still permits only **one** expanded section per workflow.
- All reusable widgets in `lisai.qt` use the host's theme. **Only**
  `python -m lisai.app` applies an application-wide stylesheet. When embedding
  LISAI in ImSwitch/ImProcess, do not call `install_standalone_theme()`.
- QDarkStyle owns tabs, splitters, groupboxes, scrollbars, text fields and
  status colors. The extra stylesheet has a few **object-name selectors** for
  the disclosure row, compact summaries, Start action, Jobs titles and log.
  There is no separate global font-size override and no custom card theme.

## Install and launch

```powershell
pip install -e ".[qt]"
pip install PySide6
python -m lisai.app --workspace E:/lisai
```

`qdarkstyle>=3.2` is included in the **optional** `[qt]` dependencies, not the
scientific base package. On a Windows GPU workstation, install `[full]` as
well to enable training. The graphical launcher fails with an actionable
message if `qdarkstyle` is missing; it does not silently render in a
partially themed state.

## Capture and verify

```powershell
$env:QT_QPA_PLATFORM = "offscreen"
python -m pytest -q tests/qt/test_ov5_imswitch_style.py tests/qt/test_ov5_jobs.py tests/qt/test_ov34_overview.py
python scripts/capture_ov5_imswitch_style.py --workspace E:/lisai --out qt_screenshots
Remove-Item Env:QT_QPA_PLATFORM
python -m lisai.app --workspace E:/lisai
```

Compare `quick_overview`, `quick_configuration`, `benchmark_overview`, and
`jobs` at 1500×900 against ImSwitch's **theme/visual language** (not its
microscope-centric dock layout). Check at 1200×800 and normal/HiDPI scaling.
For an interactive check: expand Data and Configuration repeatedly, modify
unsaved Raw YAML, switch workflows, validate, launch a **real** training job,
stop it from Jobs and inspect saved results in Inference. Confirm workspace
switching/exit guards and all existing job behavior.

### Intentional differences from the HTML mock / rejected OV-6

- No light blue-gray fake window, numbered white cards or extensive custom QSS.
- Compact rows and native Qt groupboxes replace the HTML expansion cards;
  the selected text remains visible when collapsed.
- The functional navigation, overview sidebar and Jobs list continue from
  OV-5; ImSwitch's hardware docking layout is not imposed on LISAI.
- No new scheduler, synthetic job history or curves are introduced.

The capture script does not validate GPU inference or training. Screenshots
must be checked on the intended Windows Qt binding: font metrics, focus and
HiDPI appearance vary by platform and version.
