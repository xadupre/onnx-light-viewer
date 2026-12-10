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

test("the default SDK releases resolve all archive hashes without querying GitHub", (t) => {
  const root = path.resolve(__dirname, "..");
  const cmake = readFileSync(path.join(root, "CMakeLists.txt"), "utf8");
  const version = cmake.match(/set\(_sdk_release "(\d+\.\d+\.\d+)"\)/)?.[1];
  assert.ok(version);
  const platforms = [
    ...cmake.matchAll(/set\(_asset "onnx-light-cpp-([^"]+)"\)/g),
  ].map(([, platform]) => platform);
  assert.ok(platforms.length);
  mkdirSync(path.join(root, "build"), { recursive: true });
  const directory = mkdtempSync(path.join(root, "build", "release-pins-"));
  t.after(() => rmSync(directory, { recursive: true, force: true }));
  const script = path.join(directory, "check-pins.cmake");
  const repos = ["onnx-light", "onnx-light-cpu"];
  writeFileSync(
    script,
    [
      'include("$ENV{SDK_RELEASE_HELPER}")',
      ...repos.flatMap((repo) =>
        platforms.flatMap((platform) => [
          `onnx_light_viewer_release_sha256("${repo}" "${version}" "${repo}-cpp-${platform}" hash)`,
          'string(LENGTH "${hash}" length)',
          'if(NOT hash MATCHES "^[0-9a-f]+$" OR NOT length EQUAL 64)',
          `  message(FATAL_ERROR "Invalid digest for ${repo} ${platform}")`,
          "endif()",
        ]),
      ),
      "",
    ].join("\n"),
  );
  const result = spawnSync("cmake", ["-P", script], {
    cwd: directory,
    env: {
      ...process.env,
      SDK_RELEASE_HELPER: path.join(root, "cmake", "onnx-light-release.cmake"),
    },
    encoding: "utf8",
  });
  assert.ifError(result.error);
  assert.equal(result.status, 0, result.stdout + result.stderr);
  for (const repo of repos)
    assert.equal(
      existsSync(path.join(directory, `${repo}-release.json`)),
      false,
    );
});

test("GitHub release metadata selects the requested asset and requires its SHA256", (t) => {
  const tag = "fixture-release";
  const root = path.resolve(__dirname, "..");
  mkdirSync(path.join(root, "build"), { recursive: true });
  const directory = mkdtempSync(path.join(root, "build", "release-metadata-"));
  t.after(() => rmSync(directory, { recursive: true, force: true }));
  const script = path.join(directory, "read-release.cmake");
  const metadata = path.join(directory, "release.json");
  const resultFile = path.join(directory, "sha256.txt");
  writeFileSync(
    script,
    [
      'include("$ENV{SDK_RELEASE_HELPER}")',
      'file(READ "$ENV{SDK_RELEASE_METADATA}" metadata)',
      `onnx_light_viewer_release_asset_sha256("fixture-sdk" "${tag}" "sdk.tar.gz" "\${metadata}" sha256)`,
      'file(WRITE "$ENV{SDK_RELEASE_RESULT}" "${sha256}")',
      "",
    ].join("\n"),
  );
  const run = (release) => {
    writeFileSync(metadata, JSON.stringify(release));
    return spawnSync("cmake", ["-P", script], {
      env: {
        ...process.env,
        SDK_RELEASE_HELPER: path.join(
          root,
          "cmake",
          "onnx-light-release.cmake",
        ),
        SDK_RELEASE_METADATA: metadata,
        SDK_RELEASE_RESULT: resultFile,
      },
      encoding: "utf8",
    });
  };
  const digest = "a".repeat(64);
  const valid = run({
    tag_name: tag,
    assets: [
      { name: "other.tar.gz", digest: `sha256:${"b".repeat(64)}` },
      { name: "sdk.tar.gz", digest: `sha256:${digest}` },
    ],
  });
  assert.ifError(valid.error);
  assert.equal(valid.status, 0, valid.stdout + valid.stderr);
  assert.equal(readFileSync(resultFile, "utf8"), digest);

  for (const [release, error] of [
    [
      { tag_name: "other-release", assets: [] },
      /Invalid GitHub release metadata/,
    ],
    [{ tag_name: tag, assets: [] }, /does not contain sdk\.tar\.gz/],
    [
      { tag_name: tag, assets: [{ name: "sdk.tar.gz", digest: null }] },
      /no valid SHA256 digest/,
    ],
  ]) {
    const result = run(release);
    assert.ifError(result.error);
    assert.notEqual(result.status, 0);
    assert.match(result.stderr.replace(/\s+/g, " "), error);
  }
});
