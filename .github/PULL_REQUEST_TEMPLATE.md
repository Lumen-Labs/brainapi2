<!--
Thank you for contributing to BrainAPI. Please fill in every section.
Do not include secrets, tokens or private data anywhere in this pull request.
-->

## What does this change?

<!-- A short description of the change and why it is needed. -->

## Linked issue

<!-- For example: Closes #123. For anything that is not trivial (a typo, a broken link or a one-line fix), open or claim an issue first. -->

## Type of change

- [ ] Bug fix
- [ ] New feature or connector / plugin / client
- [ ] Tests only
- [ ] Documentation only
- [ ] Tooling or build
- [ ] Other:

## Local test and lint results

Some GitHub Actions checks run on pull requests, but they are not required. Please **paste the real output** of the checks you ran locally. See CONTRIBUTING.md for the commands.

<details>
<summary>Python tests (<code>poetry run pytest -q …</code>)</summary>

```text
$ poetry run pytest -q <paths or -k expression you ran>
<paste output here>
```

</details>

<details>
<summary>Lint (<code>poetry run pylint &lt;changed files&gt;</code>) and compile check</summary>

```text
$ poetry run pylint <changed files>
<paste output here>

$ poetry run python -m compileall -q src tests deploy/backup_restore.py
<paste output here, or "no output">
```

</details>

<details>
<summary>Console / TUI / Rust (only if you changed them)</summary>

```text
$ (cd console && npm run build)
$ (cd tui && npm run typecheck && npm run build)
$ (cd mcp-stdio-http-bridge && cargo test --locked)
<paste output here>
```

</details>

If a check could not be run (for example an end-to-end test that needs Neo4j or PostgreSQL), say which one and why:

<!-- ... -->

## Checklist

- [ ] I have signed the CLA.
- [ ] I read CONTRIBUTING.md and the Code of Conduct.
- [ ] My branch is up to date with `main` and the pull request does one thing.
- [ ] I added or updated tests for my change (or explained above why none are needed).
- [ ] I pasted the output of my local test and lint runs above, and my change adds no new pylint warnings.
- [ ] I did not commit generated or local files by accident (`.env`, `tsconfig.tsbuildinfo`, `tui/src/embedded/install-extras-script.ts`, virtual environments).
- [ ] I updated the documentation or example configuration files that my change affects.
- [ ] No secrets, tokens, private URLs or personal data are in the code, tests, logs or description.
- [ ] I disclosed any use of AI tools (required). If an AI tool wrote any part of this change, I say which parts here, and I have read and run all of it: <!-- none / describe -->
