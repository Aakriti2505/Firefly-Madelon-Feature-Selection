# Experiment outputs

`run_results.json` contains the saved run configuration, dataset dimensions, baseline/random/Firefly metrics, selected feature indices, and iteration telemetry.

Generated plots from a local run are written into this directory by the experiment script. Re-run `python firefly_project.py` to regenerate outputs after downloading the dataset.

The included metrics are from the validation split used by the current implementation; see the root README for interpretation and limitations.
