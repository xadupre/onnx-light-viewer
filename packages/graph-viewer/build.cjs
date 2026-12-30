const { execFileSync } = require("node:child_process");
const { copyFileSync, readFileSync } = require("node:fs");
const { dirname, join } = require("node:path");
const { buildSync } = require("esbuild");

const typescript = dirname(require.resolve("typescript/package.json"));
execFileSync(process.execPath, [join(typescript, "bin/tsc"), "-p", __dirname], {
  stdio: "inherit",
});
copyFileSync(
  join(__dirname, "dist/index.d.ts"),
  join(__dirname, "dist/index.d.mts"),
);
copyFileSync(join(__dirname, "../../LICENSE"), join(__dirname, "LICENSE"));

const options = {
  absWorkingDir: __dirname,
  entryPoints: ["src/index.ts"],
  bundle: true,
  target: "es2022",
};
buildSync({
  ...options,
  format: "esm",
  packages: "external",
  outfile: "dist/index.mjs",
});
const dagre = dirname(require.resolve("@dagrejs/dagre/package.json"));
const notice = readFileSync(join(dagre, "dist/dagre.esm.js.LEGAL.txt"), "utf8");
buildSync({
  ...options,
  format: "iife",
  globalName: "OnnxGraphViewer",
  banner: {
    js:
      `${notice}\n` +
      "(function(root, factory) {\n" +
      "  if (typeof module === 'object' && module.exports) module.exports = factory();\n" +
      "  else if (typeof define === 'function' && define.amd) define([], factory);\n" +
      "  else root.OnnxGraphViewer = factory();\n" +
      "})(globalThis, function() {",
  },
  footer: { js: "return OnnxGraphViewer;\n});" },
  outfile: "dist/index.umd.js",
  minify: true,
  legalComments: "inline",
});
