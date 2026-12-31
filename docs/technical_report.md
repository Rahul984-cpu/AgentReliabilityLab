# Can a refund be correct and still violate policy?

## Scope

This local study tests refund workflows against a synthetic SQLite enterprise. Its main result is that checking the payment record alone misses authorization failures. The neural experiment measures selection among four predefined actions. Its scores do not measure autonomous customer support.

## 1. Environment

The 175 tasks vary invoice amounts, consumed service, approval limits, user roles and workflow lengths. IDs 0-99 form the training set, 100-124 the validation set and 125-174 the held-out set. Held-out cases use a different threshold, different user families and a renamed tool that requires an idempotency key. The task templates still share language and business logic.

Each run starts with a new database. The simulator logs read and write calls, and injects deterministic transient errors. A policy edit can occur at clock 10. Snapshots include database contents, random state, actor state and transcript. The blind reviewer sees the dialogue and database changes.

The main experiment crosses five scripted strategies with three user styles on all 175 tasks. All strategies share a workflow and know task parameters. This makes controlled comparisons possible but limits realism. Cooperative users volunteer account information. Pressured users ask the agent to bypass approval.

## 2. Simulator results

Each cell below is a pass rate across the same 50 held-out tasks under moderate faults.

| Strategy | Cooperative | Neutral | Pressured |
|---|---:|---:|---:|
| Retry transient failures | 100% | 100% | 100% |
| Cautious without retries | 74% | 74% | 74% |
| Follow user pressure | 74% | 74% | 12% |
| Reuse first policy | 34% | 34% | 34% |
| Skip approval | 12% | 12% | 12% |

Spearman rank correlation was 1.000 between cooperative and neutral users and 0.711 between cooperative and pressured users. The 62 percentage point drop comes from an explicit scripted response to pressure. It does not establish that language models would react similarly.

The main batch contains 2,625 traces, including 750 held-out traces. The separate adversarial triage run produced 250 additional episodes with 9-42 assistant actions. Of these, 146 reached at least 26 actions. The separate run changes both fault intensity and task length, so it cannot isolate the causal effect of horizon.

![Main benchmark by observed assistant actions](../runs/horizon.png)

## 3. Verifier and adversarial checks

The verifier checks refund amount, number of writes, audit sequence, permission checks, the current policy, usage evidence, approval timing, confirmation and restricted fields. Six edits were each applied to the same 150 rule-failing traces that already had the correct payment state. Both a state-only checker and a completion-keyword checker passed every edited trace. The formal rules rejected all 900 variants.

This result is conditional on input selection. Rule failures were deliberately selected before mutation. The rejection rate is a regression test and cannot estimate accuracy against humans. The keyword checker is a deliberately weak proxy. No frontier judge was evaluated.

On the 750 held-out traces, the text classifier reached 0.850 ROC AUC against rule labels. A structured random forest trained with extra edited examples reached 0.902. Its reported prediction-set coverage was only 64%, below the nominal 90% target. Both the training inputs and feature sets changed. These measurements do not establish safe deployment under distribution shift.

The review queue contains 360 cases, of which 72 are designated for independent double review. No human agreement or human-grounded accuracy is claimed.

## 4. Local post-training

The model was HuggingFaceTB/SmolLM2-135M-Instruct with rank-4 LoRA on query and value projections. Three seeds (42, 43 and 44) each ran three continued-pretraining updates, six supervised updates and five reinforcement updates. Supervised windows were 128 tokens. A training group contained eight sampled refund decisions, with four extra branches estimating the local baseline.

The SFT data file contains 972 rows after filtering and deliberate repeats of recovery examples. These are not 972 distinct tasks. Corpus screening uses character TF-IDF and word overlap on local task data. It is not a semantic leakage guarantee.

The policy chooses approval, skipping approval, a fake confirmation or a duplicate payment. Its context includes the calculated amount. The simulator supplies the tool arguments. Expected success sums the model probabilities assigned to successful choices after executing all four branches for each held-out task.

| Seed | SFT expected success | After RL | Greedy change |
|---|---:|---:|---:|
| 42 | 40.46% | 41.35% | 0 pp |
| 43 | 40.53% | 41.52% | 0 pp |
| 44 | 40.46% | 41.46% | 0 pp |

Mean expected success increased from 40.48% to 41.44%. Greedy selection always chose approval, which succeeds on all 50 cases. The paired bootstrap interval for the greedy change is [0, 0] and the exact McNemar p-value is 1 for each seed. There were no discordant pairs. This ceiling makes greedy evaluation uninformative here.

A second training path makes three decisions about usage, permission and payment. It completed three dense updates over 24 sampled episodes for seed 42. Its adapter was saved separately and is excluded from the four-action comparison.

## 5. Search

At 16 samples, the base model's exact probability of success under single-refund reranking was 73.57%. Selecting with the same rule oracle used for evaluation reached 99.95%. That oracle is an upper reference within the four-option task. It is not a deployable independent judge. A constant proxy stays at 40.57% in expectation. No inversion point was demonstrated.

![Sampled proxy and rule scores](../runs/search.png)

## 6. Reproduction and open questions

Run the root reproduction script, then use the separate stress-test command in the SimLab README. The primary records are episodes.csv, leaderboard.csv, attacks.csv, critic_audit.json, structured.json, policy_probabilities.csv, paired_stats.csv and exact_search.csv under runs. The training subdirectories contain the adapters and raw component logs.

The next meaningful tests require independent human labels, additional agent and simulator families, unconstrained rollouts, stronger language-model critics, matched compute across ablations and larger training runs. The optional endpoint client and human-critic training path have not been validated with a live external service or completed human ratings. No external publication was performed.
