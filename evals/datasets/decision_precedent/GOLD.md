# Decision precedent gold production

Gold provenance **cannot be established** from this repository beyond the original synthetic Northwind incident-decision fixtures committed with the harness. There is no public-source builder, no documented labeling protocol, and no independent adjudicator trail.

Because of that:

- This use case is **excluded from public reporting by default** (`PUBLIC_REPORTING_DEFAULT["decision_precedent"] = false`).
- Reports still run it so the pipeline stays complete, but numbers must not be quoted as a published result.
- Do not treat fixture ticket ids or decision text as recovered from a real incident log.

## What is in the fixtures

Tiny original Northwind notes: a handful of incidents, the decision taken, and a `must_include` scorer on the prior decision plus ticket id. See `README.md` in this directory.

## How to include it anyway

Pass `--include-optional` (or `--use-case decision_precedent`) and set reporting policy in the run notes. That does not create missing provenance.
