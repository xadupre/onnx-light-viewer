const assert = require("node:assert/strict");
const { execFileSync } = require("node:child_process");
const {
  copyFileSync,
  mkdirSync,
  mkdtempSync,
  readdirSync,
  rmSync,
} = require("node:fs");
const path = require("node:path");
const { test } = require("node:test");

test("the native package loads after relocation without SDK search paths", (t) => {
  const root = path.resolve(__dirname, "..");
  mkdirSync(path.join(root, "build"), { recursive: true });
  const directory = mkdtempSync(path.join(root, "build", "native package "));
  t.after(() => rmSync(directory, { recursive: true, force: true }));
  const source = path.join(root, "dist/native");
  for (const file of readdirSync(source)) {
    if (/\.(node|dll|dylib|so(?:\.\d+)*)$/.test(file)) {
      copyFileSync(path.join(source, file), path.join(directory, file));
    }
  }
  const result = execFileSync(
    process.execPath,
    [
      "-e",
      `const { onnxLightVersion } = require(process.argv[1]);
       process.stdout.write(JSON.stringify({
         onnxLightVersion,
         libraries: process.report.getReport().sharedObjects,
       }));`,
      path.join(directory, "onnx_light_viewer.node"),
    ],
    {
      cwd: directory,
      env: {
        ...process.env,
        LD_BIND_NOW: "1",
        LD_LIBRARY_PATH: "",
        DYLD_LIBRARY_PATH: "",
        DYLD_FALLBACK_LIBRARY_PATH: "",
      },
      encoding: "utf8",
    },
  );
  const { onnxLightVersion, libraries } = JSON.parse(result);
  assert.equal(
    onnxLightVersion,
    require("../dist/native/onnx_light_viewer.node").onnxLightVersion,
  );
  for (const library of libraries) {
    if (/^(?:lib)*onnx_|^(?:lib)?ml_cpu_compute/.test(path.basename(library))) {
      assert.equal(
        path.toNamespacedPath(path.dirname(library)),
        path.toNamespacedPath(directory),
        library,
      );
    }
  }
});
