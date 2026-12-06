const { spawnSync } = require("node:child_process");
const {
  existsSync,
  mkdirSync,
  readFileSync,
  writeFileSync,
} = require("node:fs");
const { availableParallelism } = require("node:os");
const path = require("node:path");

function run(command, args) {
  const result = spawnSync(command, args, { stdio: "inherit" });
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
const sdkVersion = process.env.ONNX_LIGHT_VIEWER_SDK_VERSION ?? "";
if (
  sdkVersion &&
  !/^[0-9]+\.[0-9]+\.[0-9]+(\.[0-9]+)*([-+][0-9A-Za-z._-]+)?$/.test(sdkVersion)
) {
  console.error(`Invalid GitHub release version: ${sdkVersion}`);
  process.exit(1);
}
if (localSdk && sdkVersion) {
  console.error("A GitHub SDK version cannot be combined with local SDKs.");
  process.exit(1);
}
const cached = existsSync(cache) ? readFileSync(cache, "utf8") : "";
const cachedLocalSdk = /^ONNX_LIGHT_VIEWER_USE_LOCAL_SDK:BOOL=ON\r?$/m.test(
  cached,
);
const cachedVersionValue =
  cached
    .match(
      /^ONNX_LIGHT_VIEWER_SDK_VERSION:(?:STRING|UNINITIALIZED)=(.*)\r?$/m,
    )?.[1]
    .trim() ?? "";
const cachedVersion = cachedVersionValue === "OFF" ? "" : cachedVersionValue;
const generated = existsSync(path.join(output, "cmake_install.cmake"));
const selection = localSdk
  ? "local"
  : sdkVersion
    ? `release:${sdkVersion}`
    : "pinned";
const cachedSelection = cachedLocalSdk
  ? "local"
  : cachedVersion
    ? `release:${cachedVersion}`
    : "pinned";
const selectionFile = path.join(output, ".sdk-output-selection");
const previousSelection = existsSync(selectionFile)
  ? readFileSync(selectionFile, "utf8").trim()
  : cached
    ? cachedSelection
    : "";
const cacheChanged = cached && cachedSelection !== selection;
const selectionChanged =
  previousSelection !== "clean" &&
  ((previousSelection && previousSelection !== selection) || cacheChanged);
if (selectionChanged && generated) {
  run("cmake", ["--build", output, "--config", "Release", "--target", "clean"]);
  writeFileSync(selectionFile, "clean\n");
}
// A failed configuration can leave a cache without a generated build system.
if (
  localSdk ||
  cachedLocalSdk ||
  sdkVersion ||
  cachedVersion ||
  cacheChanged ||
  (cached && !generated)
) {
  const generator = cached
    .match(/^CMAKE_GENERATOR:INTERNAL=(.*)$/m)?.[1]
    .trim();
  // cmake-js drops empty --CD values, so OFF disables a cached release.
  const args = [
    cmakeJs,
    "configure",
    "--out",
    output,
    `--CDONNX_LIGHT_VIEWER_USE_LOCAL_SDK=${localSdk ? "ON" : "OFF"}`,
    `--CDONNX_LIGHT_VIEWER_SDK_VERSION=${sdkVersion || "OFF"}`,
  ];
  if (generator) {
    args.push("--generator", generator);
  }
  run(process.execPath, args);
}
mkdirSync(output, { recursive: true });
writeFileSync(selectionFile, `${selection}\n`);
run(process.execPath, [
  cmakeJs,
  "build",
  "--out",
  output,
  "--parallel",
  String(availableParallelism()),
]);
