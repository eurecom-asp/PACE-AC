# UOT numerical audit

30 November 2026, Europe/Paris. The controlled comparison retained identical initially computed float32 costs, marginals, target indices, rank-four dev basis and bank. Stable paths cast those existing values to float64. All branches used epsilon 0.01, marginal relaxation 0.1 and the original barycentric denominator.

## Installed backend and stopping conditions

POT 0.9.3 dispatches `sinkhorn_unbalanced` to multiplicative `sinkhorn` with `reg_type="entropy"`, 1,000 maximum iterations and a 1e-6 threshold. The objective is transport cost plus epsilon times sum of G(log G − 1), plus 0.1 times each generalized KL divergence between the achieved and prescribed marginals. The reference kernel is exp(−C/epsilon). The two uniform marginals are constructed in the original float32 precision.

The standard backend starts both scalings at one. After an invalid update it restores the previous scalings and returns diag(u) K diag(v). Failure on iteration zero can therefore return the initial kernel. POT logs `err`, `logu`, `logv`. Standard error is the average of two relative maximum scaling changes. An empty error history means that no completed update has a residual. The stabilized method is available through `method="sinkhorn_stabilized"` and supports absorption threshold `tau`, verbose output and `log=True`. Its loop samples error intermittently, may absorb into potentials, and still explicitly builds an exponential kernel. Absorbed potentials can survive an early stop. We read its completed loop counter directly and reject numerical warnings even if its returned plan is finite.

Log-domain alternates log-sum-exp row and column updates with exponent 0.1/(0.1+0.01). It stops when the maximum absolute change across both log scalings is at most 1e-6. Its residual and POT's residual use different units. Column blocks combine partial row sums using log-add-exp and preserve every bank index. A normalized within-row softmax multiplies full target vectors, then a sigmoid of log row mass minus log(1e-8) applies the original damping. A legitimate positive mass below 1e-8 is retained. No clipping, cost rescaling, change of regularization or automatic fallback occurred.

## Known example on CPU

For ABA_arctic_a0034 to Chinese, 233 source frames yielded 47 sampled rows against 10,000 of 50,000 bank frames. All source, bank, basis, projected features, costs and marginals were finite. The native basis was float64 and inference used the historical float32 cast. Quartic cost statistics were min 0.00180394, mean 5504.05, median 2675.8, p90 13866.6, p95 20401.8, p99 39057, max 214182. Median C/reg was 267580. The evidence archive records all row minima, per-row nonzero kernel counts, transport mass distributions, epsilon gates and full quantiles.

| Solver | Status | Completed iterations | Last error | Total returned mass | Zero / low rows | Stage 1 shift |
|---|---|---|---|---|---|---|
| legacy | UOT_NUMERICAL_FAILURE | 0 | unavailable | 1.619873 | 3 / 22 | 1.923768 |
| stabilized | UOT_NUMERICAL_FAILURE | 0 | unavailable | 1.392956e+24 | 0 / 8 | rejected |
| log-domain | UOT_CONVERGED | 92 | 9.913818814766273e-07 | 0.05419433 | 0 / 1 | 1.573963 |

The quartic float32 kernel underflowed to exactly zero for 99.946% of entries and all entries of 9,755 columns. Float64 still lost 99.632% and 8,569 entire columns. In a separate scale-only check the quadratic-cost float64 kernel lost 97.514% and 4,814 columns. The quartic cost aggravates the scale. An explicit kernel with zeros, division during scaling and POT's initialization explain the observed warning before barycentric normalization. The 1e-8 term subsequently attenuates rows; it cannot cause the earlier divide-by-zero in Sinkhorn. Legacy returned 254 positive entries. Log-domain recovered positive mass for every row, with one genuinely below 1e-8 (minimum 1.9809e-12). Projected / orthogonal displacement averaged 1.923768 / 2.998e-06 for legacy and 1.573963 / 3.083e-06 for log-domain. POT stabilized's failed mass is included solely to diagnose the rejection.

## Historical warning coverage

We scanned 1,743 readable historical log, stdout, stderr and Slurm files under the original experiment tree. 377 files contain 29,981 actual warning messages with a numbered iteration. Counting echoed Python warning-source lines would double that total. The inventory includes line counts for overflow, underflow, invalid value, divide by zero, Sinkhorn and convergence text. Numbered iteration counts are {'0': 29981}.

| Archived scope | Readable logs | Concrete numerical warning lines |
|---|---|---|
| rootcause_v4_full/full__topk4__g0p7__a0p4/ | 2 | 0 |
| rootcause_v4_full/no_uot__topk4__g0p7__a0p4/ | 2 | 0 |
| rebuttal_slt2026_speaker_disjoint_v1/ | 29 | 12 |

Warnings can be emitted once per source location, and multiple logs may cover overlapping runs. The default full directory retains a later run that skipped 5,000 files. The historical fraction of affected conversions among the original 5,000 is unknown. The fresh matched audit records each attempt separately.
