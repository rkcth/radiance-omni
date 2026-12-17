// Lightweight zero-dependency behavioral test for web/radiance.js (runs with Node.js >= 18).
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { fileURLToPath } from "node:url";

const dir = path.dirname(fileURLToPath(import.meta.url));
const src = fs.readFileSync(path.join(dir, "..", "web", "radiance.js"), "utf8")
  .replace(/^\s*import\s+[^\n]+$/gm, "");

let registeredExt = null;
const fetched = [];
let pendingResolvers = [];

const sandbox = {
  app: {
    registerExtension(ext) {
      registeredExt = ext;
    },
  },
  api: {
    fetchApi(route, opts) {
      fetched.push({ route, opts });
      return new Promise((resolve) => {
        pendingResolvers.push(resolve);
      });
    },
  },
  console: { warn() {}, log() {} },
  alert() {},
  setTimeout,
  clearTimeout,
  AbortController,
  URLSearchParams,
  encodeURIComponent,
  Promise,
  Set,
  Array,
  Object,
  Number,
  Math,
  String,
  Boolean,
};

vm.runInNewContext(src, sandbox);
assert.ok(registeredExt, "extension should register");

function makeNode(kind, widgets, inputs = []) {
  const nodeType = { prototype: {} };
  registeredExt.beforeRegisterNodeDef(nodeType, { name: kind, display_name: kind });
  const node = {
    title: kind,
    widgets: widgets.map((w) => ({ ...w })),
    inputs,
    addWidget(type, name, val, cb) {
      const w = { type, name, value: val, callback: cb };
      this.widgets.push(w);
      return w;
    },
    setDirtyCanvas() {},
  };
  Object.setPrototypeOf(node, nodeType.prototype);
  nodeType.prototype.onNodeCreated.call(node);
  return { node, nodeType };
}

// 1. Sends X-Radiance-Proxy: 1 + X-Radiance-Api-Key header (never in URL), handles stale fetches
{
  fetched.length = 0;
  pendingResolvers.length = 0;
  const { node } = makeNode("RadianceImage", [
    { name: "server_url", value: "http://127.0.0.1:8000" },
    { name: "model", value: "qwen-image", options: ["qwen-image"] },
    { name: "size", value: "1000x1000" },
    { name: "api_key", value: "tok-123" },
  ]);
  await new Promise((r) => setTimeout(r, 20));
  assert.equal(fetched.length, 1);
  assert.equal(fetched[0].opts.headers["X-Radiance-Proxy"], "1");
  assert.equal(fetched[0].opts.headers["X-Radiance-Api-Key"], "tok-123");
  assert.ok(!fetched[0].route.includes("tok-123"), "api_key must never appear in URL");

  // Trigger a second fetch before the first resolves: first (stale) must be ignored!
  const refreshBtn = node.widgets.find((w) => w.name === "refresh model list");
  refreshBtn.callback();
  assert.equal(fetched.length, 2);

  // Resolve newer (#2) first with 32-grid card, then resolve stale (#1) with 64-grid card.
  pendingResolvers[1]({
    ok: true,
    status: 200,
    text: async () => JSON.stringify({
      data: [{ id: "qwen-image", capabilities: { image_generation: true, image_size_multiple: 32 } }],
    }),
  });
  await new Promise((r) => setTimeout(r, 10));
  assert.equal(node.title, "RadianceImage — 1000x1000 → 992x992");

  pendingResolvers[0]({
    ok: true,
    status: 200,
    text: async () => JSON.stringify({
      data: [{ id: "qwen-image", capabilities: { image_generation: true, image_size_multiple: 64 } }],
    }),
  });
  await new Promise((r) => setTimeout(r, 10));
  assert.equal(node.title, "RadianceImage — 1000x1000 → 992x992", "stale fetch must not overwrite cards");
}

// 2. Masked edit title reflects image_1 size instead of typed size
{
  const { node } = makeNode(
    "RadianceImage",
    [
      { name: "server_url", value: "" },
      { name: "model", value: "qwen-image", options: ["qwen-image"] },
      { name: "size", value: "512x512" },
    ],
    [
      { name: "image_1", link: 42 },
      { name: "mask", link: 43 },
    ],
  );
  assert.equal(node.title, "RadianceImage — image_1 size");
}

console.log("test_frontend.mjs: ALL PASS");
