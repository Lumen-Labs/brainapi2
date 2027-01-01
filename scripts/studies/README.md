# Studies

Small offline studies of fixed settings in BrainAPI. They measure behaviour and do not change product defaults.

## Entity name thresholds

`src/utils/nlp/names.py` scores two entities as `0.6 x name similarity + 0.4 x label similarity`, and `most_similar_name_with_labels_or_none` accepts a match when the score is strictly above 0.75. This study measures how often that is right on labelled name pairs, and how the answer changes with other weights and thresholds (issue #240).

### Run it

From the repository root:

```sh
python scripts/studies/entity_name_thresholds.py
```

It needs no network, model or API key, and only the `levenshtein` package that is already in `pyproject.toml`. It rewrites `entity_name_thresholds_results.md`. Options: `--pairs`, `--output`, `--seed`.

### Files

- `entity_name_thresholds.py`: the sweep and the report
- `data/entity_name_pairs.jsonl`: the labelled pairs
- `entity_name_thresholds_results.md`: generated tables, including every held-out error and the full dev sweep
- `tests/test_entity_name_thresholds.py`: unit tests

### Data, provenance and licence

All 242 pairs were written for this study and are released under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). There are two sources:

- **Contributor, 10 pairs:** Calcutta / Kolkata, Theni / Teni, Jasmine / Jazmine, UCI / University of California, Irvine, AD / Anno Domini, BC / Before Christ, Rahul / Raoul, Vignesh / Vinesh, Bronx / Bronze and Pain / Pain.
- **AI assistant (Claude), 232 pairs:** drafted by the assistant and reviewed by the contributor.

No rows were copied from an existing dataset. Organisations, places and products are real; person names are common-name combinations chosen as examples and do not refer to particular people.

| Category | Same entity? | Pairs |
|---|---|---|
| `case_punctuation` | yes | 26 |
| `abbreviation` | yes | 29 |
| `word_order` | yes | 24 |
| `accents` | yes | 22 |
| `typo` | yes | 26 |
| `spelling_variant` | yes | 6 |
| `similar_name_different_entity` (hard negatives) | no | 67 |
| `same_name_different_entity` | no | 14 |
| `unrelated_different_entity` | no | 28 |

109 of the 242 pairs (45%) are different entities. Some pairs carry different labels for the two names, such as `Company` and `Organization`, because extracted labels are not always consistent.

### Method

- Measured at commit `f3ad37a`, with `levenshtein` 0.27.6 and seed 240. No models are used.
- Each category is split in half at random: 120 dev pairs and 122 held-out pairs.
- The sweep covers name weights 0 to 1 in steps of 0.1 and thresholds 0.50 to 0.95 in steps of 0.05, which is 110 combinations. The label weight is 1 minus the name weight.
- The best settings are the ones with the highest F1 on dev. Ties go to higher precision, then to the settings closest to the current ones. The held-out half is used only for reporting.
- The study was run twice. The first run used 222 pairs. The last 20 pairs in the file, including all 10 from the contributor, were then added to cover spelling variants and more Indian names, and everything was run again. No pair was removed or relabelled. Adding pairs also changed the random split, so the held-out half is not fully untouched. Both runs chose the same settings.
- The first 222 labels were fixed before the sweep was run. Five pairs had been scored by hand earlier as worked examples: IBM / ibm, Iran / Iraq, Austria / Australia, John Smith / Joan Smith and Apple / Apple.
- "Accept every pair" is a baseline that calls everything a match. It shows how much of an F1 score comes from the mix of pairs alone.

### Results

Held-out half, 122 pairs:

| Settings | Precision | Recall | F1 | TP | FP | FN | TN |
|---|---|---|---|---|---|---|---|
| Current (0.6 / 0.4, threshold 0.75) | 0.559 | 0.493 | 0.524 | 33 | 26 | 34 | 29 |
| Best on dev (0.6 / 0.4, threshold 0.50) | 0.561 | 0.896 | 0.690 | 60 | 47 | 7 | 8 |
| Accept every pair (baseline) | 0.549 | 1.000 | 0.709 | 67 | 55 | 0 | 0 |

The best dev settings raise F1 by accepting 107 of the 122 pairs, including 47 of the 55 different-entity pairs. No combination in the grid beats the accept-everything baseline on dev F1 (0.663 against 0.710). On this set, changing the weight and threshold alone does not separate the two groups. The chosen threshold of 0.50 is the lowest value in the grid, so it is a boundary result and not an interior optimum. A threshold below 0.50 was not tested and might score a higher F1 by accepting even more pairs.

### Where the current settings fail

Counts are from the held-out half.

- **Similar names, different entities: 26 of 34 accepted.** Gambia / Zambia scores 0.900, USB-A / USB-C scores 0.880 and 2023 Annual Report / 2024 Annual Report scores 0.967. When the labels match they add 0.4, so a name ratio above about 0.583 is enough to pass.
- **Abbreviations: 13 of 15 missed.** MIT / Massachusetts Institute of Technology scores 0.490, because an initialism shares few characters with the full name.
- **Word order: 10 of 12 missed.** Cafe Luna / Luna Cafe scores 0.267 and Heathrow Airport / Airport Heathrow scores 0.700.
- **Case: 7 of 13 case and punctuation pairs missed.** The comparison is case-sensitive, so IBM / ibm gets a name ratio of 0 and a score of 0.400.
- **Different labels for the same entity.** With no label in common, the highest possible score is 0.6, so the pair can never be accepted. All four typo and accent misses are of this kind, such as Google / Gogle with `Company` and `Organization`.

The current settings rejected all 7 same-name pairs with different labels (such as Apple the company and the fruit) and all 14 unrelated pairs.

### Recommendation

Keep the current defaults for now. Lowering the threshold to 0.50 gives a higher F1 here, but mostly by accepting nearly everything. A follow-up could test normalising case, accents and word order before scoring. That is not measured here, and it would not help with similar names for different entities.

### Limits

- The set is small, and each held-out category has only 3 to 34 pairs, so small differences are not meaningful.
- The pairs are hand-picked and deliberately hard. The precision and recall here are not estimates for real ingested data, where the mix of pairs will differ.
- Each pair is scored on its own. In `KGAgentAddTripletsTool` the function picks the best of up to five candidates returned by vector search, which this study does not cover.
