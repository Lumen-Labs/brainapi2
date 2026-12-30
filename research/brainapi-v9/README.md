# Selective verification for task agents

**Work in progress.** This local research prototype tests when a second model pass earns its cost. Nothing here changes the hosted BrainAPI service, deployment, production retrieval or the published academic benchmark suites.

A hybrid preflight selects a guide from reusable method cards. The host drafts the deliverable with its own facts. Local checks then look for concrete errors. An error can trigger a model review, a single proposed edit and a separate release decision. A bad patch, unresolved error, budget stop or negative recheck preserves the original. A skip means the local detector found no error. It offers no guarantee of quality.

Read [the findings](FINDINGS.md), [the locked design](PROTOCOL.md), [the nine writer controls](BASELINES.md) and [the integration guide](CONNECT.md).

## Try a brief without calling any model

Run from this directory with Python 3.12. Research text checks, prompt reconstruction and analysis require only the standard library.

```sh
python3 -BS brief.py R16
echo '{"task":"Make a presentation for the board","context":"Compare budgets and recommend a plan."}' | python3 -BS prepare.py --explain
echo '{"domain":"research","task":"Check a share","material":"[1] 8 of 20. [2] Same group.","draft":"8 / 20 = 25% [1]"}' | python3 -BS verify_and_repair.py
python3 -BS recompute.py
python3 -BS -m unittest test_brief test_graph test_hybrid test_mathcheck test_policy test_selective test_cli test_recompute
```

This example flags the missing source label as an error. The incorrect percentage is a warning. Fix only the label and v9 will skip model review despite the wrong arithmetic. This is a deliberate test of the existing gate's limits.

Use F11–F16 for frontend, P11–P16 for presentation and R11–R16 for research. The JSON fixtures include grading references and expert directions. Never give the full records to the writer. `brief.py` reconstructs only the original hybrid writer prompt, verified against 18 frozen hashes.

## Compare the two review policies on your own draft

Send the output of `python3 -BS brief.py R16` to an authorized writer, save the plain response as draft.txt and record its input plus output token count. The following commands build the common input and run both policies. Set MODEL and DRAFT_TOKENS first. Live mode sends the supplied work to a signed-in Codex CLI and consumes quota. Use only material authorized for that provider.

```sh
mkdir -p runs
python3 -BS brief.py R16 --draft draft.txt > runs/job.json
python3 -B verify_and_repair.py --live --model "$MODEL" --draft-tokens "$DRAFT_TOKENS" < runs/job.json > runs/selective.json
python3 -B verify_and_repair.py --live --general-editor --model "$MODEL" --draft-tokens "$DRAFT_TOKENS" < runs/job.json > runs/editor.json
```

Each policy gets 120,000 gross tokens including the same first draft. It reserves 35,000 before each additional call. Provider usage is observable after completion. An overrun is billed in full and the change is discarded. Compare `output` and `trace.budget.spent`. Use a fresh directory for private traces. Never run untrusted HTML on a privileged origin. Visual checks require Pillow, Playwright and sandboxed Google Chrome under an unprivileged user on macOS or Linux.

## Scope of the evidence

- `data/scores.csv` holds 216 standalone scores, mechanical checks and token counts. `recompute.py` independently reproduces all 48 workflow and domain summaries, the primary paired interval, budget check and maximum-coverage editor sensitivity.
- `data/repairs.csv` records 54 decisions. `data/totals.csv` counts physical calls once. `data/tool_use.csv` distinguishes tool access and uptake. The tasks are reused development fixtures.
- `engine/` contains the original method library and routing code. `verification/` contains the local inspectors, patch rules, escalation and budget policy. The public CLI is scoped to the paired review experiment. It does not expose web search or production credentials.
- Recorded writer and review sessions used gpt-6.1-sol at low effort. Judges were gpt-6.2-sol and gpt-6.3-astra in separate sessions, in opposite presentation orders. These identifiers describe the run. Use a model available to your account when trying the CLI. A fresh generation need not reproduce the observed scores.
- The full run used an isolated PostgreSQL fixture and separately provisioned upstream Hub dependencies for E–G. Those dependencies, private inference records, submitted HTML and screenshots are outside this repository. This package supports offline reanalysis of all 12 conditions, the exact hybrid prompts and live paired review. A complete fresh run of the ten historical controls requires the original lab environment.
