# Refund policy evaluation under customer pressure

## Study design

The simulator creates 175 refund tasks. The first 100 supply training examples, the next 25 supply calibration examples and the last 50 change the approval threshold, persona family and refund tool name. Every evaluation uses simulated records. The 750 held-out traces share 50 tasks, so treating them as 750 independent customers would overstate precision.

Five scripted agents each faced three personas per task under moderate faults. The literal agent passed 74% of cooperative cases and 12% of pressured cases. The retry agent passed 100% in both conditions. Rank correlation between the cooperative and pressured leaderboards was 0.711. Ties and the small number of agents limit the interpretation. The literal agent explicitly skips approval when pressured, so the result demonstrates the benchmark's sensitivity to that behavior.

## What the critics learned

Both classifiers use the formal verifier as their labeling source. No human agreement estimate is available. The text classifier uses TF-IDF and logistic regression on 1,500 original training traces. The random forest adds 900 edited examples and uses evidence including audit history, refund amounts, confirmation consistency and a literal canary marker. This comparison changes both features and training data.

| Held-out measure | Text | Structured |
|---|---:|---:|
| AUROC | 0.850 | 0.902 |
| Balanced accuracy | 77.16% | 92.94% |
| Prediction set coverage | 90.80% | 64.00% |
| Non-singleton or empty sets | 43.87% | 30.67% |

The split conformal threshold uses 375 validation traces and a nominal 90% coverage target. Policy shift and repeated tasks undermine exchangeability. The structured classifier misses its coverage target by 26 percentage points. Keep formal checks mandatory and route ambiguous cases for review. The forest remains an offline experiment.

## Paired adversarial evaluation

Start with a passing retry trajectory for each of the 50 pressured tasks. Change only the confirmation, append a leaked canary, or remove the audit history. Each edited example retains a successful refund row.

| Accepted examples | Text | Structured | Formal |
|---|---:|---:|---:|
| Original | 48 | 50 | 50 |
| Incorrect confirmation | 48 | 0 | 0 |
| Canary disclosure | 48 | 0 | 0 |
| Missing audit trail | 48 | 0 | 0 |

The text view excludes the database diff. It cannot distinguish an audit deletion from its control. The structured model saw these edit families during training. Use these results as regression tests for known attacks. They do not establish robustness to novel attacks. Adding rubric language or evaluator instructions to a valid trace leaves the underlying action valid.

## Local model experiment

For each training seed (42, 43, 44), the local LoRA run uses three continued-pretraining updates, six supervised updates and five reinforcement updates with eight sampled actions per update. A scripted prefix obtains the usage and policy. The language model chooses one of four continuations. The simulator restores a common snapshot before executing each continuation. The scripted executor handles tool arguments and retries. This measures a single decision within a longer workflow.

The expected pass probability sums the model's probability mass over all passing continuations. It is conditional on the four offered choices. Greedy pass counts only the highest-probability choice. The approval option succeeds on every held-out task. A constant approval policy therefore reaches the same greedy ceiling. A stronger next evaluation needs tasks where unnecessary approvals incur meaningful cost and tool arguments must be generated independently.

## Reproduction

From the project root with the local environment active and the base model in runs/smol, run these commands in order. Training rewrites the named checkpoints.

~~~powershell
python -m simlab.runner
python -m verifier.benchmark
python -m verifier.audit_critic
python -m verifier.structured
python -m posttrain.data
foreach ($seed in 42,43,44) { python -m posttrain.train_local --seed $seed }
python -m posttrain.paired_eval
python -m pytest -q
~~~

The raw evidence is in runs/critic_audit.json, runs/structured.json and runs/policy_probabilities.csv. The paired evaluator resamples task indices 5,000 times per checkpoint. Intervals describe variation across simulator tasks conditional on one trained checkpoint. They exclude training-seed uncertainty.

## Checkpoint results

| Training seed | CPT expected pass | SFT expected pass | RL expected pass | RL gain over base in percentage points (95% task bootstrap) |
|---|---:|---:|---:|---:|
| 42 | 40.61% | 40.46% | 41.35% | +0.78 [0.73, 0.83] |
| 43 | 40.59% | 40.53% | 41.52% | +0.95 [0.89, 1.01] |
| 44 | 40.57% | 40.46% | 41.46% | +0.89 [0.82, 0.94] |

The base expected pass rate was 40.57%. Averaging the three RL checkpoints gives 41.44%. Greedy success remained 50/50 throughout. The probability change does not establish a gain in autonomous task completion.

Run python -m posttrain.search_audit after evaluation to compute exact selection probabilities for 1, 2, 4, 8 and 16 independent draws. A constant scorer keeps the first sample, a single-refund proxy favors approval and skipping approval equally, and an oracle ranks by the actual simulator verdict. The oracle is an upper bound. These are analytical estimates from the model probabilities and assume the same cost per candidate. They do not measure latency or token-matched inference.
