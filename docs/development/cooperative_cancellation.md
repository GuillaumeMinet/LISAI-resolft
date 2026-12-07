# Cooperative Stop in local LISAI workers

LISAI's local **TrainingSession** and **NoiseModelCreator** launch independent
Python workers using `QProcess`. On Windows, `QProcess.terminate()` cannot
reliably interrupt Python console processes; it posts `WM_CLOSE` instead.

For each launch, the Qt host creates a private scratch directory and supplies
`LISAI_CANCEL_FILE=<scratch>/stop.request` **only to the child environment**.
The ordinary Stop button creates that marker file. The worker calls
`lisai.infra.cancellation.check_cancelled()` at safe boundaries (training
batches/validation, histogram images, and GMM epochs). Once it observes the
request, it writes a sibling `stop.request.ack` and raises `KeyboardInterrupt`:

- Training uses its existing `interrupted` / `setup_interrupted` outcome and
  updates run metadata to **stopped**, retaining existing safe checkpoints.
- Histogram/GMM workers exit with code 130 and never publish partial results.
  Any temporary GMM weights are confined to the private scratch directory.
- TrainingSession reports **stopped** based on the worker's acknowledgement,
  not exit code alone; the training CLI can exit 0 after an interruption.
- Post-training evaluation must not prompt a Qt-owned worker for console input
  after interruption.

Force stop retains `QProcess.kill()` for an unresponsive or blocked worker.
Stopping is cooperative: long individual GPU operations, stalled data loading,
or uninterruptible extension calls may not return until their next boundary.
Closing the application requests Stop, then forces shutdown after a short
bounded grace period. No Qt dependency is introduced in the numerical code.

`check_cancelled()` has no effect without the `LISAI_CANCEL_FILE` environment
variable, preserving ordinary CLI and library use. GUI host code must clean the
private scratch directory only **after** the child terminates.
