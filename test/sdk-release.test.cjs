const assert = require("node:assert/strict");
const { spawnSync } = require("node:child_process");
const {
  mkdirSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  writeFileSync,
} = require("node:fs");
const path = require("node:path");
const { test } = require("node:test");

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
