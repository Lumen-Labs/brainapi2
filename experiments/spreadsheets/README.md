# Spreadsheet accuracy experiment

The experiment uses synthetic sales orders and two separate brains. The baseline
uses ordinary text ingestion and passage search. The spreadsheet brain uses
typed cells and PostgreSQL calculations. Use a staging stack with a private
PostgreSQL profile and a separate cache. Do not use an existing customer brain.

## Run the experiment

1. Set `SPREADSHEET_EXPERIMENT_BRAINS=spreadsheetexperiment` on BrainAPI and MaaS.
   For the isolation check also allowlist an empty `spreadsheetisolation` brain on
   BrainAPI. Create `spreadsheetbaseline`, `spreadsheetexperiment`, and
   `spreadsheetisolation` through the staging instance's normal brain creation
   flow. Keep all three private.
2. Run `python experiments/spreadsheets/fixtures.py OUTPUT_DIR` in BrainAPI.
   This writes the fixture XLSX, CSV, and independent expected answers.
3. Set `SPREADSHEET_BASELINE_PAT` and run
   `python experiments/spreadsheets/seed_baseline.py --url STAGING_API`.
   Run the MaaS evaluator with the same output directory and mode `baseline`.
4. Upload `orders.xlsx` and `january.csv` to `spreadsheetexperiment` via the
   normal file import path. Set `SPREADSHEET_EXPERIMENT_PAT` and run
   `python experiments/spreadsheets/check_api.py OUTPUT_DIR/api.json --url STAGING_API`.
   Run the MaaS evaluator with mode `experiment`, then run
   `python experiments/spreadsheets/report.py OUTPUT_DIR`.

The MaaS evaluator runs the workspace chat pipeline over HTTP against BrainAPI
with an in-memory conversation store and a local Ollama model. In the MaaS repo
run `npx tsx experiments/spreadsheets/evaluate.ts OUTPUT_DIR MODE`. Set
`SPREADSHEET_API_URL`, `SPREADSHEET_EXPERIMENT_PAT` (the PAT for the chosen
mode), and `SPREADSHEET_OLLAMA_MODEL=qwen2.5:14b`. The baseline uses the same
model. The report includes each answer, baseline passages, citations, row-set
differences, and latency.

## API

- `POST /ingest/file` routes XLSX and CSV uploads on allowlisted brains to the
  workbook store. The task ID is also the workbook ID.
- `POST /ingest/spreadsheets` accepts the same multipart file and returns the
  workbook catalog entry directly.
- `GET /retrieve/spreadsheets` lists a brain's workbooks.
- `POST /retrieve/spreadsheets/query` accepts the typed query described in OpenAPI.
  The fixture's `expected.json` includes example operations. Decimal values
  are returned as strings with type `number`. Use `next_offset` to continue a
  list. Worksheet names in a multi-sheet query must have the same headers.

The experiment accepts UTF-8 CSV with comma delimiters and XLSX with a single
header row on each worksheet. CSV numbers are inferred from decimal text,
preserving leading-zero identifiers. XLSX uses the stored numeric values,
including saved formula results, and surfaces formulas without saved results.
Upload limits are 10 MiB compressed, 64 MiB expanded, 256 columns, and 250,000
cells across sheets. Existing indexed documents keep their current ingestion
behavior outside the experiment.
