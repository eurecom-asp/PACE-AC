# Release decision

Hold public publication pending author and license review. The technical candidate can be distributed to reviewers. Keep historical-v4 with its original default legacy solver for replay. For future numerical analyses explicitly select log-domain. It converged on 120/120 historical-profile pairs; the float64 POT stabilized method failed on 120/120. None of the B attempts used a fallback.

The log-domain solver changes Stage 1: mean displacement changed from 2.1157 to 1.6348. A and C had close end metrics on this subset. C and Stage 2 alone had 55 and 54 correct targets respectively. This supports maintaining separate implementations and qualifying any Stage 1 effect claim. The manuscript profile converged on 120/120 but had WER 116.23% and 38/120 correct targets. Numerical convergence alone does not establish conversion quality.

Before public release, the authors should confirm the 5k configuration and table version, actual basis, alpha, cost, retrieval space, SECS evaluator, code license and rights for protocol identifiers. The candidate retains the original public default. Only author-approved follow-up work should address a formal 5k reproduction or a default change.
