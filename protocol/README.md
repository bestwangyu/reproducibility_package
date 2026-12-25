# Experimental protocols and manifests (v1.1.0)

This package combines the original frozen-checkpoint study with scenario replay,
online rescheduling and a reanalysis that pairs observations by base instance.

| Task | Entry point |
| --- | --- |
| Verify the distribution | [Release verifier](../scripts/verify_release.py), from the repository root: `python3 scripts/verify_release.py` |
| Interpret event timing, decisions and statistical units | [Experiment protocol](experiment_protocol.md) |
| Reproduce the original development, ablation and independent-test workflows | [Reproduction guide](REPRODUCTION.md) |
| Run the CPU extension | [Replay and online experiments](../IJPR_RUN.md) |
| Recompute the 24 development comparisons by base instance | [Reproduction guide, Section 6](REPRODUCTION.md#6-base-instance-reanalysis) |

## Provenance

- `instance_manifest.csv` and `checkpoint_manifest.csv` identify the 800 original
  instances and 19 checkpoint files by SHA-256. Newly generated instances are
  separate from this original inventory.
- `independent_test_v1.json` is the original frozen test record. Its paths and
  code hashes describe the historical experiment. The [input verifier](../verify_reproduction_inputs.py)
  maps the model paths to released checkpoints; it does not assert that later
  software revisions match the old source tree byte for byte.
- `upstream_file_provenance.csv` records unchanged matches to the audited
  upstream snapshot. Absence of a match does not establish authorship.
- `file_manifest.sha256` lists the release files except the manifest itself.
  See [license scope](../LICENSE_SCOPE.md) for the terms applicable to each asset.

Historical versions: [v1.0.0](https://doi.org/10.5281/zenodo.23040391) and
[v1.0.1](https://doi.org/10.5281/zenodo.23083696). Neither DOI identifies v1.1.0.
