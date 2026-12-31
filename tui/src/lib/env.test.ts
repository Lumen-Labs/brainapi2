import assert from "node:assert/strict";
import { chmod, mkdir, mkdtemp, readFile, rm, stat, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import { describe, test, type TestContext } from "node:test";
import {
  applyEnvValues,
  envFileToProcessEnv,
  getEnvValue,
  loadOrSeedEnv,
  readEnvFile,
  removeEnvValue,
  requireStorageKey,
  resolvedModelsMode,
  saveEnv,
  setEnvValue,
  setPipelineMode,
  writeEnvFile,
  type EnvFile,
} from "./env.js";

const STORAGE_KEY_NAME = "BRAIN_PAT_ENCRYPTION_KEY";
const PLACEHOLDER_STORAGE_KEY = fakeStorageKey(32);
const OWNER_ONLY_MODE = 0o600;
const PERMISSION_BITS = 0o777;
const POSIX_ONLY = { skip: process.platform === "win32" };
const ALL_PROVIDERS_OLLAMA_TEXT =
  "LLM_SMALL_PROVIDER=ollama\nLLM_LARGE_PROVIDER=ollama\nEMBEDDINGS_PROVIDER=ollama\n";

/** A fake storage key: byteCount copies of fillByte, in base64. */
function fakeStorageKey(byteCount: number, fillByte = 1): string {
  return Buffer.alloc(byteCount, fillByte).toString("base64");
}

async function createTempDir(context: TestContext): Promise<string> {
  const directory = await mkdtemp(path.join(tmpdir(), "brainapi-tui-env-"));
  context.after(() => rm(directory, { recursive: true, force: true }));
  return directory;
}

/** Path of a .env in a new temporary directory. The file itself is not created. */
async function tempEnvPath(context: TestContext): Promise<string> {
  return path.join(await createTempDir(context), ".env");
}

function restoreProcessEnv(key: string, previousValue: string | undefined): void {
  if (previousValue === undefined) {
    delete process.env[key];
    return;
  }
  process.env[key] = previousValue;
}

/** Sets a process env variable and restores its previous value when the test ends. */
function setProcessEnv(context: TestContext, key: string, value: string): void {
  const previousValue = process.env[key];
  context.after(() => restoreProcessEnv(key, previousValue));
  process.env[key] = value;
}

/** Points BRAINAPI_HOME, which env.ts resolves its paths from, at a temporary directory. Returns its source/ folder. */
async function useTempBrainapiHome(context: TestContext): Promise<string> {
  const home = await createTempDir(context);
  const sourceDirectory = path.join(home, "source");
  await mkdir(sourceDirectory);
  setProcessEnv(context, "BRAINAPI_HOME", home);
  return sourceDirectory;
}

async function envFromText(context: TestContext, text: string): Promise<EnvFile> {
  const filePath = await tempEnvPath(context);
  await writeFile(filePath, text, "utf8");
  return readEnvFile(filePath);
}

async function permissionsOf(filePath: string): Promise<number> {
  const fileStats = await stat(filePath);
  return fileStats.mode & PERMISSION_BITS;
}

describe("readEnvFile", () => {
  test("returns an empty env for a missing file", async (context) => {
    const directory = await createTempDir(context);

    const env = await readEnvFile(path.join(directory, "missing.env"));

    assert.deepEqual(env.lines, []);
    assert.equal(env.keyIndex.size, 0);
  });

  test("rejects when the path is a directory", async (context) => {
    const directory = await createTempDir(context);

    await assert.rejects(readEnvFile(directory), { code: "EISDIR" });
  });

  test("keeps comments, blank lines and lines without = but does not index them as keys", async (context) => {
    const env = await envFromText(context, "# COMMENT=1\n   # INDENTED_COMMENT=2\n\nNOEQUALS\nKEY=3\n");

    assert.deepEqual(env.lines, ["# COMMENT=1", "   # INDENTED_COMMENT=2", "", "NOEQUALS", "KEY=3"]);
    assert.deepEqual([...env.keyIndex.keys()], ["KEY"]);
  });

  test("strips CRLF line endings from values", async (context) => {
    const env = await envFromText(context, "A=1\r\nB=2\r\n");

    assert.deepEqual(env.lines, ["A=1", "B=2"]);
    assert.equal(getEnvValue(env, "A"), "1");
    assert.equal(getEnvValue(env, "B"), "2");
  });

  test("ignores spaces around keys and values", async (context) => {
    const env = await envFromText(context, "  A = 1  \n");

    assert.equal(getEnvValue(env, "A"), "1");
  });

  test("uses the last occurrence of a repeated key", async (context) => {
    const env = await envFromText(context, "A=1\nA=2\n");

    assert.equal(getEnvValue(env, "A"), "2");
  });
});

describe("setEnvValue", () => {
  test("updates an existing key in place", async (context) => {
    const env = await envFromText(context, "A=1\nB=2\nC=3\n");

    setEnvValue(env, "B", "changed");

    assert.deepEqual(env.lines, ["A=1", "B=changed", "C=3"]);
  });

  test("appends a new key to an empty env", async (context) => {
    const env = await envFromText(context, "");

    setEnvValue(env, "NEW", "value");

    assert.deepEqual(env.lines, ["NEW=value"]);
    assert.equal(getEnvValue(env, "NEW"), "value");
  });

  test("appends a new key after the existing lines", async (context) => {
    const env = await envFromText(context, "A=1\n# note\n");

    setEnvValue(env, "NEW", "value");

    assert.deepEqual(env.lines, ["A=1", "# note", "NEW=value"]);
    assert.equal(getEnvValue(env, "NEW"), "value");
  });

  const quotingCases = [
    { title: "leaves a plain value unquoted", value: "plain", expectedLine: "K=plain" },
    { title: "writes an empty value as two quotes", value: "", expectedLine: 'K=""' },
    { title: "quotes a value with a space", value: "two words", expectedLine: 'K="two words"' },
    { title: "quotes a value with #", value: "before#after", expectedLine: 'K="before#after"' },
    { title: "quotes a value with =", value: "left=right", expectedLine: 'K="left=right"' },
    { title: "quotes a value with a single quote", value: "it's", expectedLine: 'K="it\'s"' },
  ];
  for (const quotingCase of quotingCases) {
    test(quotingCase.title, async (context) => {
      const env = await envFromText(context, "");

      setEnvValue(env, "K", quotingCase.value);

      assert.deepEqual(env.lines, [quotingCase.expectedLine]);
      assert.equal(getEnvValue(env, "K"), quotingCase.value);
    });
  }

  test("drops the spaces around a key and value when it rewrites the line", async (context) => {
    const env = await envFromText(context, "  A = 1  \n");

    setEnvValue(env, "A", "2");

    assert.deepEqual(env.lines, ["A=2"]);
  });
});

describe("removeEnvValue", () => {
  test("removes the key and still updates the right line for a later key", async (context) => {
    const env = await envFromText(context, "A=1\nB=2\nC=3\n");

    removeEnvValue(env, "A");
    setEnvValue(env, "C", "changed");

    assert.deepEqual(env.lines, ["B=2", "C=changed"]);
    assert.equal(getEnvValue(env, "A"), undefined);
  });

  test("changes nothing for an unknown key", async (context) => {
    const env = await envFromText(context, "A=1\nB=2\n");

    removeEnvValue(env, "MISSING");

    assert.deepEqual(env.lines, ["A=1", "B=2"]);
  });
});

describe("applyEnvValues", () => {
  test("skips undefined values and writes numbers as text, including 0", async (context) => {
    const env = await envFromText(context, "KEPT=old\n");

    applyEnvValues(env, { KEPT: undefined, ZERO: 0, TEXT: "x" });

    assert.deepEqual(env.lines, ["KEPT=old", "ZERO=0", "TEXT=x"]);
  });
});

describe("getEnvValue", () => {
  test("returns undefined for an absent key and an empty string for an empty one", async (context) => {
    const env = await envFromText(context, "EMPTY=\n");

    assert.equal(getEnvValue(env, "ABSENT"), undefined);
    assert.equal(getEnvValue(env, "EMPTY"), "");
  });

  test("keeps = signs inside the value", async (context) => {
    const env = await envFromText(context, "PAIR=left=right\n");

    assert.equal(getEnvValue(env, "PAIR"), "left=right");
  });
});

describe("writeEnvFile", () => {
  test("leaves nothing of a longer existing file and ends with one newline", async (context) => {
    const filePath = await tempEnvPath(context);
    await writeFile(filePath, "FIRST=a-much-longer-old-value\nSECOND=old\n", "utf8");
    const env = await envFromText(context, "A=1\n");

    await writeEnvFile(filePath, env);

    assert.equal(await readFile(filePath, "utf8"), "A=1\n");
  });

  test("creates a new file readable by its owner only", POSIX_ONLY, async (context) => {
    const filePath = await tempEnvPath(context);
    const env = await envFromText(context, "A=1\n");

    await writeEnvFile(filePath, env);

    assert.equal(await permissionsOf(filePath), OWNER_ONLY_MODE);
  });

  test("restricts an existing file to its owner", POSIX_ONLY, async (context) => {
    const filePath = await tempEnvPath(context);
    await writeFile(filePath, "A=old\n", "utf8");
    await chmod(filePath, 0o644);
    const env = await envFromText(context, "A=1\n");

    await writeEnvFile(filePath, env);

    assert.equal(await permissionsOf(filePath), OWNER_ONLY_MODE);
  });
});

describe("loadOrSeedEnv", () => {
  test("prefers .env over .env.example", async (context) => {
    const sourceDirectory = await useTempBrainapiHome(context);
    await writeFile(path.join(sourceDirectory, ".env"), "A=user\n", "utf8");
    await writeFile(path.join(sourceDirectory, ".env.example"), "A=example\n", "utf8");

    const env = await loadOrSeedEnv();

    assert.equal(getEnvValue(env, "A"), "user");
  });

  test("seeds from .env.example when .env is missing", async (context) => {
    const sourceDirectory = await useTempBrainapiHome(context);
    await writeFile(path.join(sourceDirectory, ".env.example"), "A=example\n", "utf8");

    const env = await loadOrSeedEnv();

    assert.equal(getEnvValue(env, "A"), "example");
  });

  test("rejects instead of falling back to .env.example when .env is a directory", async (context) => {
    const sourceDirectory = await useTempBrainapiHome(context);
    await mkdir(path.join(sourceDirectory, ".env"));
    await writeFile(path.join(sourceDirectory, ".env.example"), "A=example\n", "utf8");

    await assert.rejects(loadOrSeedEnv(), { code: "EISDIR" });
  });
});

describe("saveEnv", () => {
  test("writes to source/.env, where loadOrSeedEnv reads it back", async (context) => {
    const sourceDirectory = await useTempBrainapiHome(context);
    const env = await envFromText(context, "A=saved\n");

    await saveEnv(env);
    const reloaded = await loadOrSeedEnv();

    assert.equal(getEnvValue(reloaded, "A"), "saved");
    assert.equal(await readFile(path.join(sourceDirectory, ".env"), "utf8"), "A=saved\n");
  });
});

describe("setPipelineMode", () => {
  test("changes only the PIPELINE_MODE line", async (context) => {
    const sourceDirectory = await useTempBrainapiHome(context);
    const filePath = path.join(sourceDirectory, ".env");
    await writeFile(filePath, "# note\nA=1\nPIPELINE_MODE=accurate\n", "utf8");

    await setPipelineMode("lightweight");

    assert.equal(await readFile(filePath, "utf8"), "# note\nA=1\nPIPELINE_MODE=lightweight\n");
  });
});

describe("resolvedModelsMode", () => {
  const modeCases = [
    {
      title: "is local when all three providers are ollama, whatever MODELS_MODE says",
      text: `${ALL_PROVIDERS_OLLAMA_TEXT}MODELS_MODE=remote\n`,
      expected: "local",
    },
    {
      title: "follows MODELS_MODE=remote when the small LLM is not ollama",
      text: [
        "LLM_SMALL_PROVIDER=openai",
        "LLM_LARGE_PROVIDER=ollama",
        "EMBEDDINGS_PROVIDER=ollama",
        "MODELS_MODE=remote",
      ].join("\n"),
      expected: "remote",
    },
    {
      title: "follows MODELS_MODE=remote when the large LLM is not ollama",
      text: [
        "LLM_SMALL_PROVIDER=ollama",
        "LLM_LARGE_PROVIDER=openai",
        "EMBEDDINGS_PROVIDER=ollama",
        "MODELS_MODE=remote",
      ].join("\n"),
      expected: "remote",
    },
    {
      title: "follows MODELS_MODE=remote when the embeddings are not ollama",
      text: [
        "LLM_SMALL_PROVIDER=ollama",
        "LLM_LARGE_PROVIDER=ollama",
        "EMBEDDINGS_PROVIDER=openai",
        "MODELS_MODE=remote",
      ].join("\n"),
      expected: "remote",
    },
    {
      title: "follows MODELS_MODE=local when only two providers are ollama",
      text: [
        "LLM_SMALL_PROVIDER=ollama",
        "LLM_LARGE_PROVIDER=ollama",
        "MODELS_MODE=local",
      ].join("\n"),
      expected: "local",
    },
    { title: "is remote without MODELS_MODE", text: "", expected: "remote" },
    { title: "is remote for an invalid MODELS_MODE", text: "MODELS_MODE=hybrid\n", expected: "remote" },
  ];
  for (const modeCase of modeCases) {
    test(modeCase.title, async (context) => {
      const env = await envFromText(context, modeCase.text);

      assert.equal(resolvedModelsMode(env), modeCase.expected);
    });
  }
});

describe("requireStorageKey", () => {
  test("accepts 32 bytes in standard base64", () => {
    assert.doesNotThrow(() => requireStorageKey(PLACEHOLDER_STORAGE_KEY));
  });

  const rejectedKeys = [
    { title: "rejects a missing key", value: undefined },
    { title: "rejects an empty key", value: "" },
    { title: "rejects 31 bytes", value: fakeStorageKey(31) },
    { title: "rejects 33 bytes", value: fakeStorageKey(33) },
    { title: "rejects a key without padding", value: PLACEHOLDER_STORAGE_KEY.replace(/=+$/, "") },
    {
      title: "rejects the URL-safe alphabet",
      // 0xff bytes encode to "/", which URL-safe base64 writes as "_".
      value: fakeStorageKey(32, 0xff).replaceAll("/", "_"),
    },
    { title: "rejects a trailing newline", value: `${PLACEHOLDER_STORAGE_KEY}\n` },
  ];
  for (const rejectedKey of rejectedKeys) {
    test(rejectedKey.title, () => {
      assert.throws(() => requireStorageKey(rejectedKey.value), new RegExp(STORAGE_KEY_NAME));
    });
  }
});

describe("envFileToProcessEnv", () => {
  test("prefers file values and keeps the rest of the process env", async (context) => {
    setProcessEnv(context, "TUI_TEST_SHARED", "from-process");
    setProcessEnv(context, "TUI_TEST_PROCESS_ONLY", "kept");
    const env = await envFromText(context, "TUI_TEST_SHARED=from-file\n");

    const processEnv = envFileToProcessEnv(env);

    assert.equal(processEnv.TUI_TEST_SHARED, "from-file");
    assert.equal(processEnv.TUI_TEST_PROCESS_ONLY, "kept");
  });

  test("keeps the process env storage key when the file has a blank one", async (context) => {
    setProcessEnv(context, STORAGE_KEY_NAME, PLACEHOLDER_STORAGE_KEY);
    const env = await envFromText(context, `${STORAGE_KEY_NAME}=\n`);

    const processEnv = envFileToProcessEnv(env);

    assert.equal(processEnv[STORAGE_KEY_NAME], PLACEHOLDER_STORAGE_KEY);
  });

  test("prefers the storage key from the file over the process env one", async (context) => {
    const processKey = fakeStorageKey(32, 2);
    setProcessEnv(context, STORAGE_KEY_NAME, processKey);
    const env = await envFromText(context, `${STORAGE_KEY_NAME}=${PLACEHOLDER_STORAGE_KEY}\n`);

    const processEnv = envFileToProcessEnv(env);

    assert.equal(processEnv[STORAGE_KEY_NAME], PLACEHOLDER_STORAGE_KEY);
  });

  test("derives MODELS_MODE from the providers in the file, not from the process env", async (context) => {
    setProcessEnv(context, "MODELS_MODE", "remote");
    const env = await envFromText(context, ALL_PROVIDERS_OLLAMA_TEXT);

    const processEnv = envFileToProcessEnv(env);

    assert.equal(processEnv.MODELS_MODE, "local");
  });
});
