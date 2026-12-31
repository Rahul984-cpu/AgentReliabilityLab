# Post-training

Run `python reproduce.py --train` from the root to rebuild all local training stages. For individual runs with the base model already in runs/smol, use the following commands.

```shell
python -m posttrain.data
python -m posttrain.train_local --seed 42
python -m posttrain.multiturn --seed 42 --mode dense
python -m posttrain.evaluate_local
python -m posttrain.paired_eval
python -m posttrain.search_audit
```

The corpus uses local tool signatures and short operating instructions. Character TF-IDF similarity and word 13-grams filter overlap. SFT uses assistant-only targets, MinHash deduplication and recovery oversampling. The default run uses 128-token windows. The short training schedule is for pipeline validation.

The single-decision trainer samples four possible actions at the refund gate. The multi-turn trainer additionally chooses whether to ask about usage and check permission. Dense credit uses four restored continuations at each gate. Only sampled action tokens contribute to the gradient and KL. All surrounding tool arguments and workflow steps are scripted. A failed action can still mutate the sandbox.

Use `--cpt 0` or `--random-sft` on train_local for ablations. The multi-turn trainer expects the default SFT adapter for the chosen seed. Choose sparse, shaped or dense on multiturn. Use a separate output directory before repeating a run if previous artifacts must be preserved.

The evaluation scripts compare the four-action policy, not the three-decision adapter. Exact search integrates probabilities over four possible outcomes. It is not a free-form language model benchmark.
