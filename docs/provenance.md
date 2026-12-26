# Code provenance

This repository contains the simulation and analysis code, experiment settings, local study plans, mathematical certificates and a selected mission replay. The manuscript, internal reviews and full run archives are stored separately.

## Release preparation

The research code was reformatted and comments and docstrings were removed for this distribution. The command-line demos and the overview plot were added for readers. Checksums in this tree cover the distributed files. They support replay and integrity checks. They cannot establish the dates of the original plans.

The release check compared a 5,120-mission auction cell and a 38,400-mission follow-up with the archived records. Scientific fields agreed row by row, excluding machine-dependent timing. The separate six-robot follow-up reproduced all 324 raw and processed files byte for byte.

OpenAI Codex assisted with study design, software implementation, simulation, analysis, writing and internal review. All experiments in this repository are simulations.

## Benchmark code

The validation modules include adapted files from [CV MRTA Benchmark](https://github.com/jlott22/CV_MRTA_Benchmark/tree/6c7b7e5ac508a9a50cdd2938ca02c0da023c9e1e) by James Lott and Vahraz Honary. Their MIT notices and citation metadata are preserved. The manifests record the upstream revision and the file identifiers for the distributed versions.

| Module | Notice | Citation | Source manifest |
|:--|:--|:--|:--|
| Bundle auction | [MIT license](../research/validation_bundle/LICENSE) | [Citation](../research/validation_bundle/CITATION.cff) | [Files](../research/validation_bundle/PROVENANCE.json) |
| Collaborative visit | [MIT license](../research/validation_cv/upstream/LICENSE) | [Citation](../research/validation_cv/upstream/CITATION.cff) | [Files](../research/validation_cv/upstream/PROVENANCE.json) |
