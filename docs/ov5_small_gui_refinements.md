# OV-5 ImSwitch style — small follow-up

This patch applies **after** `LISAI_OV5_ImSwitch_Style.patch` on OV-5. It does not require or include OV-6.

- The collapsed Data/Configuration disclosure uses a **text chevron** (`›`), avoiding the oversized native `QToolButton.RightArrow` glyph under QDarkStyle. Expanded group boxes keep their existing small text chevron (`⌄`). Content, selection, and unsaved YAML are unchanged.
- Configuration browser entries display **relative path only**, once per entry. The full description remains in the tooltip; configuration loading/selection is unchanged.
- The separate Benchmark **Dataset tools** group has been removed. The expanded **Data** panel already contains **Use existing** and **Create / import / prepare** (through the existing `DatasetLibraryWidget`). No data functionality was removed.
- In the Noise Models panel, **Files available** means both required files are present, not that they have been independently calibrated/validated against a particular microscope. The browser does not load, measure, or scientifically validate the noise model; scientific compatibility remains the user's responsibility. Missing files still disable selection.
- The standalone GUI remembers the **last successfully opened workspace** in native per-user `QSettings` (`LISAI/Standalone`, `workspace/last_opened`). On a normal launch without `--workspace`, it attempts to reopen that workspace. If the stored path cannot be validated, the chooser opens with the old path and an actionable error. Choosing a workspace or using the in-app Change button updates this preference. An explicit CLI `--workspace` applies to that launch without overwriting the remembered GUI default. CLI, Python API, `LISAI_HOME`, and experiment-config-root selection are unchanged.

## Manual Windows checks

1. Open without `--workspace`, select a valid workspace, close and reopen: the chooser should not appear.
2. Change workspace inside LISAI, close and reopen: the new workspace should open automatically.
3. Launch once with `--workspace E:/temporary`: it should use that workspace but preserve the previously remembered default.
4. Remove or rename the remembered workspace, reopen: the chooser should show the previous path and validation failure.
5. Expand/collapse Data/Configuration in both training workflows at different Windows scaling factors, and check the small chevrons, text and no lost unsaved edits.
6. Browse Saved/Presets/Examples/Templates: each list item should show only its relative path.
7. In Benchmark Data, verify both existing and import/preparation modes remain reachable without the duplicate Dataset tools group.
8. In Noise Models, verify available/incomplete entries and that selection still requires both files.

Qt offscreen and actual Windows GUI checks should run in an environment with PySide6 and QDarkStyle installed. This patch does not change training, preprocessing, or inference algorithms.
