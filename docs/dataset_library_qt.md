# UX-4 — Dataset Library and independent training-data selection

The embeddable `DatasetLibraryWidget(settings)` offers two separate areas:

- **Browse existing datasets** (default): read-only source inventories,
  prepared streams with roles, formats, split counts, preparation status and
  warnings. Select an input and optional GT. Clicking *Use for this training
  session* emits a `PreparedTrainingSelection` value.
- **Create / import / prepare**: reuses the existing registered-source and
  preprocessing engine through `DatasetPreparationWidget(management_only=True)`.
  It never requires or modifies a training YAML.

`DatasetSelectorWidget(settings)` is a compact summary and entry point. In the
standalone app the `TrainingDataWidget` embeds both widgets: an initial
**Choose dataset** view and a full **Dataset Library** view. Qt hosts may embed
them independently. The former "Apply selected dataset to configuration"
interaction has been removed.

Backend API (no Qt):

```python
from lisai.application import (
    select_prepared_training_data, validate_prepared_training_selection,
)

selection = select_prepared_training_data(
    settings, "Vimentin_benchmark", data_type="recon",
    input_key="resolft", target_key="conf",
)
# No files or YAML are modified.
validated = validate_prepared_training_selection(selection, settings=settings)
fields = validated.training_fields()
```

The immutable selection stores the selected preprocessed representation, a registry/file
inventory revision token, and the exact routing/data fields required by the
training backend. It accepts **Preprocessed** outputs;
Outputs without train/val TIFFs cannot be selected. Paired streams must have matching filenames
in each split. The selection is revalidated during preview and immediately before launch (UX-5),
including when the dataset has changed since it was selected.

**UX-5 integration:** Dataset selection remains independent of the editor.
When the user previews or starts training, `compose_training_setup()` overlays
this validated selection into a *private effective YAML*. It is frozen through
`prepare_training_submission()` only when Start is pressed; neither browsing nor
selecting data changes the reusable training YAML.
