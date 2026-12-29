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
    /set\(_sdk_release "0\.3\.0"\)/,
  );
  mkdirSync(path.join(root, "build"), { recursive: true });
  const directory = mkdtempSync(path.join(root, "build", "release-pins-"));
  t.after(() => rmSync(directory, { recursive: true, force: true }));
  const script = path.join(directory, "check-pins.cmake");
  const assets = [
    [
      "onnx-light",
      "linux-aarch64.tar.gz",
      "9ef1cdfe353f62ede0cecdef77c9177764a1493dde710f5a9a00fd8f0e8c1a99",
    ],
    [
      "onnx-light",
      "linux-x86_64.tar.gz",
      "4a22a1a95260526cef6132266e3d36bed28ae5f9effb9362c8caae3aa9d2beb2",
    ],
    [
      "onnx-light",
      "macos-universal2.tar.gz",
      "74435d215127a40501cfe9c29efdc54210291a44cc96f747ddd3d05bdfcbca41",
    ],
    [
      "onnx-light",
      "windows-AMD64.zip",
      "80f15d3d88cb590eaa855b46deb72bd236f6b9d9c1c4f57c6b0a3a5e07b2c030",
    ],
    [
      "onnx-light",
      "windows-ARM64.zip",
      "3f9ec1f7e32ea09663ff9d6d9fa9698074a63eea2937b1d056d83ddd8819cac5",
    ],
    [
      "onnx-light-cpu",
      "linux-aarch64.tar.gz",
      "bee61eb751a42f61b033538d1c45d167338b4c802c2d9ac84a8be37d535f9572",
    ],
    [
      "onnx-light-cpu",
      "linux-x86_64.tar.gz",
      "ecb0ccf5d8269fbbc02344242dfe0cd827f41dfd47318968a5425b9c033fbff3",
    ],
    [
      "onnx-light-cpu",
      "macos-universal2.tar.gz",
      "4c2eb9500f9efb403d79de25a7fd5ef8cdf2265a7e0f88dcbd9aac4b1bfb7152",
    ],
    [
      "onnx-light-cpu",
      "windows-AMD64.zip",
      "b7a4156655ae113982ee698c63c4197d5975c975f854faee8ff81f9a63cbc5a7",
    ],
    [
      "onnx-light-cpu",
      "windows-ARM64.zip",
      "c04ea1f8da0698397ab730289fc132b6647a94665cc0d4077b3ee74a6220f1c3",
    ],
  ];
  writeFileSync(
    script,
    [
      'include("$ENV{SDK_RELEASE_HELPER}")',
      ...assets.flatMap(([repository, platform, digest]) => [
        `onnx_light_viewer_release_sha256("${repository}" "0.3.0" "${repository}-cpp-${platform}" actual)`,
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
      'set(ONNX_LIGHT_VIEWER_ONNX_LIGHT_RELEASE_KEY "0.3.0/other.tar.gz")',
      'onnx_light_viewer_release_sha256("onnx-light" "0.3.0" "other.tar.gz" actual)',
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
