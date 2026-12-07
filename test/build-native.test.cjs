const assert = require("node:assert/strict");
const { spawnSync } = require("node:child_process");
const {
  existsSync,
  mkdirSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  writeFileSync,
} = require("node:fs");
const path = require("node:path");
const { test } = require("node:test");

const root = path.resolve(__dirname, "..");

function createProject(t) {
  const buildRoot = path.join(root, "build");
  mkdirSync(buildRoot, { recursive: true });
  const project = mkdtempSync(path.join(buildRoot, "native-recovery-"));
  t.after(() => rmSync(project, { recursive: true, force: true }));
  writeFileSync(
    path.join(project, "package.json"),
    JSON.stringify({ binary: { napi_versions: [8] } }),
  );
  return project;
}

function runBuild(project, env = {}) {
  return spawnSync(
    process.execPath,
    [path.join(root, "scripts/build-native.cjs")],
    {
      cwd: project,
      env: {
        ...process.env,
        HOME: project,
        TMPDIR: project,
        TMP: project,
        TEMP: project,
        ONNX_LIGHT_VIEWER_USE_LOCAL_SDK: "0",
        ONNX_LIGHT_VIEWER_SDK_VERSION: "",
        ...env,
      },
      encoding: "utf8",
    },
  );
}

test("native builds recover after a failed CMake configuration", (t) => {
  const project = createProject(t);
  const cmakeLists = path.join(project, "CMakeLists.txt");
  writeFileSync(
    cmakeLists,
    'cmake_minimum_required(VERSION 3.24)\nproject(recovery LANGUAGES NONE)\nmessage(FATAL_ERROR "deliberate configuration failure")\n',
  );

  const failed = runBuild(project);
  assert.ifError(failed.error);
  assert.notEqual(failed.status, 0);
  assert.match(
    failed.stdout + failed.stderr,
    /deliberate configuration failure/,
  );
  assert.doesNotMatch(
    failed.stderr,
    /node:child_process|Error: Command failed:/,
  );

  const nativeBuild = path.join(project, "build", "native");
  assert.ok(existsSync(path.join(nativeBuild, "CMakeCache.txt")));
  const sentinel = path.join(nativeBuild, "keep-me.txt");
  writeFileSync(sentinel, "preserve");
  const stillFailed = runBuild(project);
  assert.ifError(stillFailed.error);
  assert.notEqual(stillFailed.status, 0);
  assert.match(
    stillFailed.stdout + stillFailed.stderr,
    /deliberate configuration failure/,
  );
  assert.equal(readFileSync(sentinel, "utf8"), "preserve");

  writeFileSync(
    cmakeLists,
    [
      "cmake_minimum_required(VERSION 3.24)",
      "project(recovery LANGUAGES NONE)",
      'message(STATUS "configuration ran")',
      'add_custom_target(recovery ALL COMMAND "${CMAKE_COMMAND}" -E touch "${CMAKE_BINARY_DIR}/built.txt")',
      "",
    ].join("\n"),
  );

  const recovered = runBuild(project);
  assert.ifError(recovered.error);
  assert.equal(recovered.status, 0, recovered.stdout + recovered.stderr);
  assert.ok(existsSync(path.join(nativeBuild, "built.txt")));
  assert.equal(readFileSync(sentinel, "utf8"), "preserve");

  const incremental = runBuild(project);
  assert.ifError(incremental.error);
  assert.equal(incremental.status, 0, incremental.stdout + incremental.stderr);
  assert.doesNotMatch(
    incremental.stdout + incremental.stderr,
    /configuration ran/,
  );
});

test("native builds reconfigure when switching between local and release SDKs", (t) => {
  const project = createProject(t);
  writeFileSync(
    path.join(project, "CMakeLists.txt"),
    [
      "cmake_minimum_required(VERSION 3.24)",
      "project(selection LANGUAGES NONE)",
      'option(ONNX_LIGHT_VIEWER_USE_LOCAL_SDK "Use local SDKs" OFF)',
      'file(WRITE "${CMAKE_BINARY_DIR}/selected.txt" "${ONNX_LIGHT_VIEWER_USE_LOCAL_SDK}")',
      "",
    ].join("\n"),
  );
  for (const local of ["0", "1", "0"]) {
    const result = runBuild(project, {
      ONNX_LIGHT_VIEWER_USE_LOCAL_SDK: local,
    });
    assert.ifError(result.error);
    assert.equal(result.status, 0, result.stdout + result.stderr);
    assert.equal(
      readFileSync(path.join(project, "build/native/selected.txt"), "utf8"),
      local === "1" ? "ON" : "OFF",
    );
  }
});

test("native builds recover after a failed CMake generation", (t) => {
  const project = createProject(t);
  writeFileSync(
    path.join(project, "CMakeLists.txt"),
    [
      "cmake_minimum_required(VERSION 3.24)",
      "project(recovery LANGUAGES CXX)",
      "add_executable(recovery missing.cpp)",
      "",
    ].join("\n"),
  );
  const failed = runBuild(project);
  assert.ifError(failed.error);
  assert.notEqual(failed.status, 0);
  assert.match(failed.stdout + failed.stderr, /Cannot find source file/);

  writeFileSync(
    path.join(project, "missing.cpp"),
    "int main() { return 0; }\n",
  );
  const recovered = runBuild(project);
  assert.ifError(recovered.error);
  assert.equal(recovered.status, 0, recovered.stdout + recovered.stderr);
});
