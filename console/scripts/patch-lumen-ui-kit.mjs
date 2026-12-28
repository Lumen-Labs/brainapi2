import { readFile, writeFile } from "node:fs/promises";

const uiKitRoot = new URL("../node_modules/lumen-ui-kit/", import.meta.url);
const metadata = JSON.parse(
  await readFile(new URL("package.json", uiKitRoot), "utf8"),
);

if (metadata.version !== "0.1.3") {
  console.log(
    `Skipping the lumen-ui-kit graph drag hotfix for version ${metadata.version}.`,
  );
  process.exit(0);
}

async function patchFile(relativePath, edits) {
  const file = new URL(relativePath, uiKitRoot);
  let source = await readFile(file, "utf8");
  let changed = false;

  for (const { before, after, marker } of edits) {
    if (source.includes(marker)) continue;
    if (!source.includes(before)) {
      throw new Error(
        `Unable to apply the lumen-ui-kit graph drag hotfix to ${relativePath}.`,
      );
    }
    source = source.replace(before, after);
    changed = true;
  }

  if (changed) await writeFile(file, source);
  return changed;
}

const modelChanged = await patchFile("dist/graph/vis-model.js", [
  {
    marker: "export function toVisDraggableNodeUpdate",
    before: `export function toVisEdgeVisualUpdate(record) {`,
    after: `export function toVisDraggableNodeUpdate(id) {
    return { id, fixed: { x: false, y: false } };
}
export function toVisEdgeVisualUpdate(record) {`,
  },
]);

const canvasChanged = await patchFile("dist/graph/graph-canvas.js", [
  {
    marker: "toVisDraggableNodeUpdate, toVisEdgeVisualUpdate",
    before:
      "resolveVisNetworkOptions, toVisEdgeVisualUpdate, toVisInitialNode",
    after:
      "resolveVisNetworkOptions, toVisDraggableNodeUpdate, toVisEdgeVisualUpdate, toVisInitialNode",
  },
  {
    marker: 'network.on("dragStart"',
    before: `            network.on("dragEnd", ({ nodes: draggedNodes }) => {`,
    after: `            network.on("dragStart", ({ nodes: draggedNodes }) => {
                nodeData.update(draggedNodes.map((id) => toVisDraggableNodeUpdate(String(id))));
            });
            network.on("dragEnd", ({ nodes: draggedNodes }) => {`,
  },
]);

console.log(
  modelChanged || canvasChanged
    ? "Applied the lumen-ui-kit graph drag hotfix."
    : "The lumen-ui-kit graph drag hotfix is already applied.",
);

