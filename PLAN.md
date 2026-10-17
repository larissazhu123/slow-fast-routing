# Analysis plan written before computing the routing results

Compare the paper's reported policy ordering with a reduced-scale experiment on the public SASRec Beauty sequences. We do not have the original trained branch predictions. Do not select models, seeds or budgets by final-item results.

| Evidence | Selection within groups | Group allocation alone |
| --- | --- | --- |
| Learned versus globally random | Can be positive | Can be positive |
| Learned versus reassignment within the same history length and popularity quintile | Positive | Zero in expectation |

Use at least five interactions per user. Fit an item cosine matrix on all but the last two interactions of eligible users. Fast scores from the last item. Slow reads the history twice using similarity-based attention. Fit a small neural gate on penultimate-item differences in NDCG@10. Hold the final item out. Use five gate initialization and minibatch seeds 11, 22, 33, 44, 55. Keep the data and branches fixed.

Primary budget 40%, secondary budgets 20% and 60%. Compute uniform and stratified reassignment expectations analytically. Report paired differences, sample SD across fits, and an interval over users for the primary contrast. HR@10 is secondary. Show the subgroup pattern and check whether Fast and global random are beaten before interpreting the mechanism. A wide interval including zero is inconclusive. Use a group-only control to check the intervention. Cost refers to branch activations. No claims about hardware speed.

## Protocol correction after pilot inspection

In the pilot, the focal prefix itself was part of the similarity matrix. Every last prefix item co-occurred with all earlier items during gate training, so the related fraction was always one. At test time this was rarely true. An almost zero training scale saturated the hidden units. The unchanged pilot CSVs are under pilot/. To remove this mechanical signal, assign users to two fixed random folds (seed 567) and build each fold's item matrix from the other fold's training prefixes. Keep the same users, model, features, seeds, training targets, matching rule and budgets. Verify nonconstant scales and score diversity. Results after this correction are diagnostic, not a fresh holdout.
