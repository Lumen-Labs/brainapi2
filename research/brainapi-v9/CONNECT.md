# Connect an agent to BrainAPI v9

Use the v7 hybrid retriever to guide the first draft. V9 then checks the draft locally. A finding marked `error` opens a metered review when the budget allows. Warnings stay in the audit. A skipped review still leaves the writer's original output available.

## Inspect without a model

Run from the prototype directory with Python 3.12. Text checks and retrieval use the standard library.

```sh
echo '{"task":"Make a presentation for the board","context":"Compare budgets and recommend a plan."}' | python3 -BS prepare.py --explain
echo '{"domain":"research","task":"Check a share","material":"[1] 8 of 20. [2] Same group.","draft":"8 / 20 = 25% [1]"}' | python3 -BS verify_and_repair.py
python3 -BS -m unittest test_graph test_hybrid test_mathcheck test_policy test_cli
```

The example returns the original draft with `trace.would_review` set to true. Missing source marker [2] triggers review. The arithmetic inconsistency is a warning. Fixing only the citation would therefore leave an incorrect percentage that v9 would skip. A skip never certifies factual or visual quality.

Supported formats are a research memo of up to 330 words with [1] and [2] source labels, four static 1280 × 720 HTML slides, and a standalone HTML frontend checked at 1280 and 390 pixels wide. Visual checks require Python packages Pillow and Playwright plus Google Chrome. Use an unprivileged macOS or Linux account with the Chromium sandbox available. Run `python3 -B -m unittest test_browser` to test that setup. The browser worker uses a time limit and offline isolation. Treat all generated HTML as untrusted, even after review. Keep it away from trusted origins and private data.

## Enable metered review

Supply a JSON object with `domain` (`research`, `frontend` or `presentation`), `task`, `draft` and optional `material`. Include the full original writer message as `writer_request` to preserve the exact guide, evidence and output constraints. Otherwise the CLI reconstructs a short prompt using the v7 retriever, the domain's default format and an optional `contract` string.

With an authorized, signed-in Codex CLI, set `DRAFT_TOKENS` to the measured gross token count of the actual draft. Set `MODEL` to an available model. Only use data authorized for that provider. A flagged draft may send the brief, guidance, artifact and applicable rendered previews to the configured model.

```sh
python3 -B verify_and_repair.py --live --draft-tokens "$DRAFT_TOKENS" --model "$MODEL" < input.json > response.json
```

Each gross count equals input tokens including cached input, plus output tokens including reasoning. Count neither cached nor reasoning tokens twice. The default `--limit 120000` includes the draft and at most three calls for review, repair and recheck. Each call needs at least 35,000 tokens remaining before it starts. Provider usage arrives after a call ends. An overrun is charged and the edit is discarded. Missing usage stops the CLI with exit code 1, the original draft and `unmetered` status.

Read `output` for the selected artifact, `trace.status` for the decision, `trace.budget.spent` for metered end-to-end usage and `post_draft_calls` for individual provider counters. Save the response securely. The optional `--output-dir` must name a new directory. Its local observations, previews and proposed revisions can contain private material. Other working files are temporary.

## Use the Python interface

1. Call `engine.hybrid.prepare(task, material)` and include the returned `guide` alongside the original request, evidence and output contract. Keep existing system rules. Record the full writer message and generation usage.
2. Call `verification.selective.assess(domain, writer_request, material, draft, folder, invoke, draft_tokens=gross)` with a fresh private directory. The callback `invoke(stage, prompt, images)` returns a pair of parsed JSON and measured positive gross tokens. Each call must use a fresh, tool-free session. Keep all attempt costs, including failed attempts.
3. Return the selected artifact and retain the audit privately. Only `accepted` represents a released repair. `skipped`, `budget`, `unchanged` and `rejected` preserve the draft. Handle browser failures as unverified. Keep private facts, drafts and decisions out of the shared knowledge library.

## Compare the general editor

Run the same input a second time with `--general-editor` and the same model, draft usage and allowance. This control uses the same draft, guide, previews and patch format. It reviews every draft with a general prompt, withholds detector feedback and makes its own release decision. Both live runs consume quota. Without `--live` the command only inspects the draft locally.
