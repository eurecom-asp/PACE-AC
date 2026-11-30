# Reproducibility and version provenance

This record describes the RC2 source lineage and two distinct editing profiles. Do not attach the published numerical results to the manuscript-specification profile without running and verifying it.

## Historical V4 profile

The archived runner `run_spot_ac_ablation_batch_v4.py` calls `selective_uot_align` and then `hard_retrieve_features`. The historical cost is `ot.dist(..., metric="sqeuclidean") ** 2`; with the default POT metric this is fourth-power Euclidean distance. Source and bank are strided by 5 for Stage 1. The transport plan maps to a full-dimensional barycenter, interpolated to the original source length. The difference is projected with `U @ U.T` and added with alpha. Stage 2 subsamples the bank by `match_stride=5`, resizes the edited sequence to the source duration in frames (linear interpolation, `align_corners=False`), computes full WavLM-space cosine distances, averages top-k original vectors and calculates `query + gamma*(mean-query)`. Synthesis uses the local archived WavLM-Large layer 6 and prematched HiFi-GAN, followed by peak normalization to -1 dBFS. The original source feature extractor uses no VAD by default in conversion/bank construction. The original bank selector uses feature L2 norm, a per-utterance random sample capped at 20, and per-label reservoir sampling seeded with 1234.

The August four-fold locked configuration confirms alpha=.4, gamma=.7, topk=4, reg=.01, reg_m=.1, strides=5, q=.25 and cap=50k. All 5,000 fold conversions were newly generated, with fold counts 1230/1250/1250/1270; no skips/failures. This establishes a historical configuration, not equivalence to the latest manuscript.

The April default 5k folder has a later run record that selects the no-gender-decorrelation basis but **skips all 5,000 existing files**. It does not establish the basis used to generate those files. The August audit's archived merged table lists WER=.160348, CER=.083008, STOI=.802013, ECAPA similarity=.582669, and target accuracy=.3896 for `full__topk4__g0p7__a0p4`, matching the paper's rounded controlled-fusion row. The individual April summary later collected in the evidence reports WER=.158582, CER=.081834, STOI=.802013, ECAPA=.582812, Resemblyzer=.800261, target accuracy=.3896. The differences in WER/CER and basis provenance remain unresolved. The paper's reported SECS=.583 matches ECAPA, not the available Resemblyzer value. Plotting code in the archive maps `spk_spksim_mean` to SECS.

The archived V4 `full_space_uot` branch changes **Stage 1** to unprojected transport/update, not Stage 2 ranking. Its historical alpha=.6 operating point is not the same ablation as the manuscript's "Original WavLM retrieval". Both are explicitly distinguished in the public launcher.

## Manuscript-specification profile

The September 19 manuscript and September 28 LaTeX source describe alpha=1, gamma=.7, k=4, squared Euclidean projected-space UOT cost, and accent-space cosine retrieval with full-vector gathering. This implementation changes only these explicit mathematical/parameter choices, preserving the original backend and duration handling. It defaults to no additional striding (the manuscript states a 50k bank but does not state the V4 match/downsample strides); users may explicitly choose strides to test a computational approximation. The four-dimensional basis is retained from the historical configuration. The manuscript describes frame-level standardized PLS and does not specify gender-direction removal; use `--layer 6 --frame-level` and `learn_subspaces_ablation.py --no_gender_decorrelation` when constructing a manuscript-style basis. Neither this basis nor this profile has been verified against the reported tables.

The older archived CPE-AC release README already states alpha=1, but its runner still ranks full-dimensional vectors. Its nested runnable dependency files were not in the supplied archive. It cannot resolve the above inconsistencies.

## Fitting artifacts

The archived `learn_subspaces.py` fits shrinkage LDA (`solver=lsqr`, `shrinkage=auto`) for the gender direction, StandardScaler followed by PLS with one-hot accent labels, QR, gender-direction removal and QR. It applies the fitted basis to raw representations during inference. The older `extract_embeddings.py` actually takes the final WavLM layer by default and stores temporal block averages. Earlier launchers specify 0.5 s blocks and hops. The original `emb_l2` files and generation log were not included; their exact provenance remains unresolved. The release extractor supports explicit layer and frame-level options and disallows silent random-backbone fallback; the model loader refuses missing model weights. These are safety/portability fixes, not a claim that new feature extraction exactly regenerates the archived basis.

## Evidence available at initial RC assembly

The statements below describe the initial source-only archive. The final asset registry and validation report supersede those availability and verification statements.

- Original full training metadata/split ordering, exact embedding-generation log, large target banks, original WavLM/HiFi-GAN checkpoint hashes and audio were not supplied. Use exact original artifacts for reproduction; regenerate only as a separate experiment.
- Historical accent evaluator path now contains unrelated accent-identification plotting code; it is deliberately not copied. The clean CPE-AC classifier evaluator and the August crossfit evaluator are supplied, using the verified classifier ID and revision. The April evaluator's exact batching/preprocessing cannot be asserted identical.
- Historical package freeze contains NumPy 2.2.6 together with SciPy 1.10.1 and POT 0.9.3. The release pins NumPy 1.26.4 as a compatibility choice, not a claim of an exact original environment.
- No DART/MLV model implementations/checkpoints were present; this is the PACE method repository, not a full release of external baseline training.
- Unit tests and CLI checks are not a waveform or 5k reproduction. Before claiming numerical reproduction, run a small conversion with the original weights/banks, then compare the verified operating points and resolve manuscript/source discrepancies. Confirm paper-specific licensing and dataset sharing rights before public distribution.

## Provenance mapping

`source_map.json` lists archived source-relative names and SHA256 hashes of the originals and release files. The public protocol CSVs preserve original row order and utterance IDs, with private paths converted to dataset-relative paths. `protocols/` contains no audio or transcripts. The original basis arrays and unredacted experiment evidence are distributed separately to the author, not in this public candidate.
