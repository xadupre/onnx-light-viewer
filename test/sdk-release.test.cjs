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

test("pinned SDK releases use the published digests without querying GitHub", (t) => {
  const root = path.resolve(__dirname, "..");
  assert.match(
    readFileSync(path.join(root, "CMakeLists.txt"), "utf8"),
    /set\(_sdk_release "0\.2\.13"\)/,
  );
  mkdirSync(path.join(root, "build"), { recursive: true });
  const directory = mkdtempSync(path.join(root, "build", "release-pins-"));
  t.after(() => rmSync(directory, { recursive: true, force: true }));
  const script = path.join(directory, "check-pins.cmake");
  const assets = [
    [
      "onnx-light",
      "linux-aarch64.tar.gz",
      "148e5dd9502e964f01ad7ae124e0e5de36de6d66b47c6e1d63e9241de647897f",
    ],
    [
      "onnx-light",
      "linux-x86_64.tar.gz",
      "a4c43a24fae90af9559a64eb8b937b8091f8bfbddf06b1fa95a90def8026a53e",
    ],
    [
      "onnx-light",
      "macos-universal2.tar.gz",
      "273347284d65b15c495cbb1d6539ae4b5ff12b3c19b9600fc42952febec607f8",
    ],
    [
      "onnx-light",
      "windows-AMD64.zip",
      "1d021c75e9354380b44084bd14ccc75f3e639c290da6301166a93391bfc7fdea",
    ],
    [
      "onnx-light",
      "windows-ARM64.zip",
      "1b3caf1f39b60c58baa7d20fb3117618cdd47900efe900b482e089263c638b3a",
    ],
    [
      "onnx-light-cpu",
      "linux-aarch64.tar.gz",
      "1e968f86d199e6135e182bba042cb3302a47e9df3e98363c49d5c70620fd83f3",
    ],
    [
      "onnx-light-cpu",
      "linux-x86_64.tar.gz",
      "9ebd26b0051bbf083d6e76bb4271786801c55447f70832716f66dd8c5a0c7cf7",
    ],
    [
      "onnx-light-cpu",
      "macos-universal2.tar.gz",
      "f79da0410340c3af14c2c58ad2b5920ec3bf8ded4d5e5465abd69584b184f6df",
    ],
    [
      "onnx-light-cpu",
      "windows-AMD64.zip",
      "7859d4e886689a68b780b2d9fb9ea917a041551ed02b875bb7eac3081f7c4169",
    ],
    [
      "onnx-light-cpu",
      "windows-ARM64.zip",
      "03f4c6f441f20323d876679b7954be45b3ea4bb933be7106aeba2e847b77a259",
    ],
  ];
  writeFileSync(
    script,
    [
      'include("$ENV{SDK_RELEASE_HELPER}")',
      ...assets.flatMap(([repository, platform, digest]) => [
        `onnx_light_viewer_release_sha256("${repository}" "0.2.13" "${repository}-cpp-${platform}" actual)`,
        `if(NOT actual STREQUAL "${digest}")`,
        `  message(FATAL_ERROR "Unexpected digest for ${repository} ${platform}")`,
        "endif()",
      ]),
      'set(ONNX_LIGHT_VIEWER_ONNX_LIGHT_RELEASE_KEY "other/onnx-light-cpp-linux-x86_64.tar.gz")',
      'set(ONNX_LIGHT_VIEWER_ONNX_LIGHT_RELEASE_SHA256 "cached-digest")',
      'onnx_light_viewer_release_sha256("onnx-light" "other" "onnx-light-cpp-linux-x86_64.tar.gz" actual)',
      'if(NOT actual STREQUAL "cached-digest")',
      '  message(FATAL_ERROR "Other versions should use the existing cache")',
      "endif()",
      'set(ONNX_LIGHT_VIEWER_ONNX_LIGHT_RELEASE_KEY "0.2.13/other.tar.gz")',
      'onnx_light_viewer_release_sha256("onnx-light" "0.2.13" "other.tar.gz" actual)',
      'if(NOT actual STREQUAL "cached-digest")',
      '  message(FATAL_ERROR "Other assets should use the existing cache")',
      "endif()",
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
  assert.equal(
    existsSync(path.join(directory, "onnx-light-release.json")),
    false,
  );
  assert.equal(
    existsSync(path.join(directory, "onnx-light-cpu-release.json")),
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
