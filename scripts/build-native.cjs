const { spawnSync } = require("node:child_process");
const { existsSync, readFileSync } = require("node:fs");
const { availableParallelism } = require("node:os");
const path = require("node:path");

function run(args) {
  const result = spawnSync(process.execPath, args, { stdio: "inherit" });
  if (result.error) {
    throw result.error;
  }
  if (result.signal) {
    console.error(`Native build terminated by ${result.signal}.`);
    process.exit(1);
  }
  if (result.status !== 0) {
    process.exit(result.status);
  }
}

const cmakeJs = require.resolve("cmake-js/bin/cmake-js");
const output = "build/native";
const cache = path.join(output, "CMakeCache.txt");
const localSdk = process.env.ONNX_LIGHT_VIEWER_USE_LOCAL_SDK === "1";
const cached = existsSync(cache) ? readFileSync(cache, "utf8") : "";
const cachedLocalSdk = /^ONNX_LIGHT_VIEWER_USE_LOCAL_SDK:BOOL=ON\r?$/m.test(
  cached,
);
// A failed configuration can leave a cache without a generated build system.
if (
  localSdk ||
  cachedLocalSdk ||
  (cached && !existsSync(path.join(output, "cmake_install.cmake")))
) {
  const generator = cached
    .match(/^CMAKE_GENERATOR:INTERNAL=(.*)$/m)?.[1]
    .trim();
  const args = [
    cmakeJs,
    "configure",
    "--out",
    output,
    `--CDONNX_LIGHT_VIEWER_USE_LOCAL_SDK=${localSdk ? "ON" : "OFF"}`,
  ];
  if (generator) {
    args.push("--generator", generator);
  }
  run(args);
}
run([
  cmakeJs,
  "build",
  "--out",
  output,
  "--parallel",
  String(availableParallelism()),
]);
