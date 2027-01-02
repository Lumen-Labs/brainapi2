# Selective verification pilot

**v9 mainly saved review calls.** Its blind scores tied v8 on all 18 briefs. It used 36.6% fewer gross tokens than v8 and 38.0% fewer than the general editor. The pilot did not establish superiority or equivalence to the editor.

The strongest result was concentrated in slides. Four decks triggered all four specialist reviews. Mean presentation quality rose from 8.625 to 9.125. The general editor reached 9.125 too. Every frontend and research draft passed the local gate unchanged. These 18 known development briefs offer little evidence about semantic errors or harder held-out tasks.

## Standalone results

Each workflow includes first-draft input, cached reads and output, plus any reviews, repairs and release checks. Uncached is uncached input plus output. A full pass requires all checks for that brief. Scores average the two blind AI ratings per brief, then the 18 brief means.

| ID | Workflow | Quality / 10 | Full passes / 18 | Gross tokens | Uncached |
|---|---|---:|---:|---:|---:|
| A | Simple | 8.889 | 12 | 344,132 | 72,388 |
| B | Expert directions | 8.833 | 15 | 339,115 | 80,811 |
| C | Web search | 8.806 | 11 | 802,275 | 207,927 |
| D | Static skill | 8.694 | 15 | 337,675 | 82,955 |
| E | Optional current retrieval | 9.083 | 15 | 317,892 | 80,580 |
| F | Current plus universal skill | 9.042 | 15 | 819,780 | 76,972 |
| G | Universal skill plus graph | 9.014 | 14 | 893,856 | 102,923 |
| H | v5 adaptive | 8.889 | 13 | 352,940 | 96,812 |
| I | v7 hybrid draft | 9.056 | 14 | 359,471 | 80,815 |
| J | v8 always verify | 9.222 | 18 | 997,615 | 281,455 |
| K | v9 selective | 9.222 | 18 | 632,379 | 183,995 |
| L | General editor | 9.236 | 16 | 1,020,530 | 282,866 |

All writers received identical task facts. Library-backed treatments used the same method cards with different delivery policies. A–C intentionally lacked the shared library. Web search was used on all briefs. E never invoked retrieval. F made 18 calls with just one useful return, 15 empty and two invalid. G received usable guidance 15 times. E–G reflect agent uptake and a local pinned fixture. They cannot establish production system quality or isolate graph value.

## The paired comparison

J, K and L share the exact I draft, request, guide and initial screenshots. K ran first. J reused the specialist calls on triggered tasks and reviewed the remaining drafts. L had its own sessions and previews with no detector feedback. Both K and L had a 120,000 gross token allowance per brief and up to three post-draft calls each. No overrun or retry occurred. Exact duplicate submissions appeared once on each randomized panel. The second judge saw reversed order. Their ratings were propagated to duplicates.

| Domain | v7 | v8 | v9 | Editor | v9 gross | Editor gross |
|---|---:|---:|---:|---:|---:|---:|
| Frontend | 8.833 | 8.833 | 8.833 | 8.833 | 136,515 | 291,417 |
| Presentation | 8.625 | 9.125 | 9.125 | 9.125 | 383,332 | 433,648 |
| Research | 9.708 | 9.708 | 9.708 | 9.750 | 112,532 | 295,465 |

v9 won one, tied 15 and lost two against L. Thirteen outputs were byte-identical. The mean paired difference was −0.014 points. The 95% percentile interval was −0.056 to +0.028 across 20,000 paired, domain-stratified bootstrap draws. The two judge differences were +0.028 and −0.056. Judges were separate sessions from one provider. One draw per writer and brief leaves model variability unmeasured.

The score difference between v9 and its shared v7 draft was +0.167 with a descriptive 95% interval of +0.069 to +0.264. The extra 272,908 tokens resolved four slide-fit failures. The general editor left seven pixels of vertical overflow on P12 and two on P16. Relaxing the one-pixel tolerance to seven erases the difference in full passes. On R16 the editor mistakenly flagged a 330-word draft as too long. Its rewrite clarified a calculation and scored 0.25 higher. A clean local scan missed that opportunity.

## What happens at the same actual spending limit?

With the common drafts already paid for, v9 spent 272,908 additional tokens. Replaying only the editor's complete runs on the four triggered briefs would cost 628,651 gross tokens including all drafts, score 9.222 and pass 16 briefs. This matched v9's mean at 3,728 fewer tokens. Routing appears to explain the savings better than specialist editing alone.

We also enumerated all 68,400 affordable subsets of observed editor runs within v9's aggregate budget. Unselected briefs kept I. The best hindsight allocation scored 9.222. The maximum number of reviews was 11. All 12 subsets of that size scored 9.056 because they favored cheap unchanged drafts. This retrospective calculation assumes observed costs and outcomes. It does not show how well an independent agent could choose what to review.

The physical run consumed 5,866,339 tokens across 220 writer and reviewer calls plus 1,292,331 across 36 judging calls, 7,158,670 total. Shared work is charged once there. No dollar costs are inferred. Development and local diagnostics are excluded. [Recompute the estimates](recompute.py) from the [numeric observations](data/scores.csv).

## Next test

Compare a specialist and a generic editor with identical routing on fresh tasks. Include semantic defects, low-risk warnings and visible clipping, then ask human reviewers to assess utility. Treat this branch as exploratory research.
