const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const path = require("node:path");
const { test } = require("node:test");
const MarkdownIt = require("markdown-it");
const { skipSdkReplay } = require("./helpers/sdk-replay.cjs");

test("SDK replay skips expire above onnx-light 0.2.3", () => {
  for (const version of [
    "0.1.10",
    "0.2.2",
    "0.2.3",
    "0.2.3-rc.1",
    "0.2.3+build",
  ])
    assert.match(skipSdkReplay(version), /xadupre\/onnx-light#5756/);
  for (const version of [
    "0.2.4",
    "0.2.4.1",
    "0.2.4-rc.1",
    "0.2.5",
    "0.2.10",
    "0.3.0",
    "1.0.0",
  ])
    assert.equal(skipSdkReplay(version), false);
  assert.throws(() => skipSdkReplay("invalid"), /Invalid onnx-light version/);
});

function workflow(name) {
  return readFileSync(
    path.resolve(__dirname, "..", ".github", "workflows", name),
    "utf8",
  );
}

const documentation = workflow("documentation.yml");

test("extension release versions stay consistent", () => {
  const manifest = JSON.parse(
    readFileSync(path.resolve(__dirname, "..", "package.json"), "utf8"),
  );
  const lock = JSON.parse(
    readFileSync(path.resolve(__dirname, "..", "package-lock.json"), "utf8"),
  );
  const changelog = readFileSync(
    path.resolve(__dirname, "..", "CHANGELOGS.md"),
    "utf8",
  );
  assert.equal(lock.version, manifest.version);
  assert.equal(lock.packages[""].version, manifest.version);
  assert.equal(changelog.match(/^(\d+\.\d+\.\d+) \(/m)[1], manifest.version);
});

test("VS Code types stay pinned to the minimum supported engine", () => {
  const manifest = JSON.parse(
    readFileSync(path.resolve(__dirname, "..", "package.json"), "utf8"),
  );
  const lock = JSON.parse(
    readFileSync(path.resolve(__dirname, "..", "package-lock.json"), "utf8"),
  );
  assert.match(manifest.engines.vscode, /^\^\d+\.\d+\.\d+$/);
  const version = manifest.engines.vscode.slice(1);
  assert.equal(manifest.devDependencies["@types/vscode"], version);
  assert.equal(lock.packages[""].devDependencies["@types/vscode"], version);
  assert.equal(lock.packages["node_modules/@types/vscode"].version, version);
});

test("nightly coverage retains the three reports as a workflow artifact", () => {
  const source = workflow("coverage.yml");
  assert.match(source, /uses: actions\/upload-artifact@/);
  assert.match(source, /name: coverage-reports/);
  assert.match(source, /build\/coverage\/typescript\/lcov\.info/);
  assert.match(source, /build\/coverage\/cpp\.xml/);
  assert.match(source, /build\/coverage\/python\.xml/);
  assert.match(source, /if-no-files-found: error/);
});

test("nightly coverage builds the webview library before compiling the extension", () => {
  const source = workflow("coverage.yml");
  assert.match(source, /npm run build:webview\s+npm exec -- tsc -p \./);
});

test("CI runs unit tests on Linux, Windows and macOS ARM64 without building documentation", () => {
  const source = workflow("tests.yml");
  assert.match(source, /runs-on: \$\{\{ matrix\.os \}\}/);
  assert.match(source, /os: \[ubuntu-24\.04, windows-latest, macos-latest\]/);
  assert.match(source, /run: npm test/);
  assert.doesNotMatch(source, /sphinx/);
  assert.match(source, /uses: actions\/setup-python@/);
  assert.match(source, /python -m pip install -r test\/requirements\.txt/);
});

test("native and Python SDK pins use the same release", () => {
  const cmake = readFileSync(
    path.resolve(__dirname, "..", "CMakeLists.txt"),
    "utf8",
  );
  const version = cmake.match(/set\(_sdk_release "(\d+\.\d+\.\d+)"\)/)?.[1];
  assert.ok(version, "Default native SDK release is missing");
  assert.ok(
    workflow("tests.yml").includes(
      `ONNX_LIGHT_VIEWER_SDK_VERSION: "${version}"`,
    ),
  );

  for (const [name, file] of [
    ["onnx-light", "requirements.txt"],
    ["onnx-light-cpu", "requirements-cpu.txt"],
  ]) {
    const lines = readFileSync(path.resolve(__dirname, file), "utf8").split(
      /\r?\n/,
    );
    assert.ok(lines.includes(`${name}==${version}`), `${name} pin`);
    assert.ok(
      lines.includes(
        `--find-links https://github.com/xadupre/${name}/releases/expanded_assets/${version}`,
      ),
      `${name} release source`,
    );
    for (const line of lines.filter((line) => line.startsWith(`${name} @ `))) {
      assert.ok(
        line.startsWith(
          `${name} @ https://github.com/xadupre/${name}/releases/download/${version}/${name.replaceAll("-", "_")}-${version}-`,
        ),
        line,
      );
    }
  }
});

test("C++ formatting has a dedicated job with a pinned clang-format version", () => {
  const source = workflow("tests.yml");
  const formatting = source
    .split("  clang-format:\n")[1]
    .split("\n  tests:")[0];
  assert.match(formatting, /runs-on: ubuntu-24\.04/);
  assert.match(formatting, /uses: actions\/checkout@/);
  assert.match(formatting, /sudo apt-get install -y clang-format-18/);
  assert.match(
    formatting,
    /git ls-files -z '\*\.cc' '\*\.h' \| xargs -0 clang-format-18 --dry-run --Werror/,
  );
  assert.doesNotMatch(formatting, /npm|python|needs:/);
  assert.doesNotMatch(source, /run: clang-format --dry-run/);
});

test("documentation runs weekly or manually in a Linux-only workflow", () => {
  assert.match(documentation, /cron: "0 3 \* \* 1"/);
  assert.match(documentation, /^  workflow_dispatch:/m);
  assert.doesNotMatch(documentation, /^  (push|pull_request):/m);
  assert.match(documentation, /runs-on: ubuntu-latest/);
  assert.match(
    documentation,
    /python -m sphinx -n -W --keep-going -b html docs build\/docs\/html/,
  );
  assert.doesNotMatch(documentation, /matrix:|macos-|windows-/);
});

test("documentation uses Python 3.13 for Sphinx 9.2 compatibility", () => {
  assert.match(documentation, /python-version: "3\.13"/);
});

test("documentation landing page displays the package version and generation date", () => {
  const config = readFileSync(
    path.resolve(__dirname, "..", "docs", "conf.py"),
    "utf8",
  );
  const index = readFileSync(
    path.resolve(__dirname, "..", "docs", "index.rst"),
    "utf8",
  );
  assert.match(config, /release = json\.loads\(/);
  assert.match(
    config,
    /Path\(__file__\)\.resolve\(\)\.parents\[1\] \/ "package\.json"/,
  );
  assert.match(config, /\)\["version"\]/);
  assert.match(index, /^Version: \|release\|$/m);
  assert.match(config, /^today_fmt = "%Y-%m-%d"$/m);
  assert.match(index, /^Last generated: \|today\|$/m);
});

test("changelog renders PR references without forced line breaks", () => {
  const changelog = readFileSync(
    path.resolve(__dirname, "..", "CHANGELOGS.md"),
    "utf8",
  );
  const references = [
    ...changelog.matchAll(
      /https:\/\/github\.com\/xadupre\/onnx-light-viewer\/pull\/(\d+)/g,
    ),
  ];
  assert.ok(references.length > 0);
  const html = new MarkdownIt({ breaks: true }).render(changelog);
  assert.doesNotMatch(html, /<br\s*\/?>/);
  for (const [url, number] of references) {
    assert.ok(html.includes(`<a href="${url}">#${number}</a>`), url);
  }
});

test("documentation uses relative paths for its own pages and CLI output examples", () => {
  const links = readFileSync(
    path.resolve(__dirname, "..", "docs", "links.rst"),
    "utf8",
  );
  assert.match(links, /:doc:`Documentation <index>`/);
  assert.doesNotMatch(
    links,
    /https:\/\/xadupre\.github\.io\/docs\/onnx-light-viewer\//,
  );
  const exporting = readFileSync(
    path.resolve(__dirname, "..", "docs", "features", "exporting_models.rst"),
    "utf8",
  );
  assert.match(exporting, /--output_path \.\/new-export/);
  assert.doesNotMatch(exporting, /\/path\/to\//);
});

test("releases package Linux, Windows and macOS for x64 and ARM64", () => {
  const source = workflow("release.yml");
  assert.match(source, /runs-on: \$\{\{ matrix\.os \}\}/);
  for (const target of [
    "linux-x64",
    "linux-arm64",
    "win32-x64",
    "win32-arm64",
    "darwin-x64",
    "darwin-arm64",
  ]) {
    assert.ok(source.includes(`target: ${target}`));
  }
  assert.match(source, /os: macos-15-intel\s+target: darwin-x64/);
  assert.match(source, /os: macos-latest\s+target: darwin-arm64/);
  assert.doesNotMatch(source, /sphinx|setup-python/);
  assert.doesNotMatch(source, /vsce package[^\n]*--no-dependencies/);
});

test("README uses a PNG ONNX badge for VSIX packaging and retains the SVG source", () => {
  const readme = readFileSync(
    path.resolve(__dirname, "..", "README.md"),
    "utf8",
  );
  assert.equal(
    readme.split("[![Uses ONNX](media/onnx-badge.png)](https://onnx.ai/)")
      .length - 1,
    2,
    "Both the displayed badge and the reuse example must use the PNG",
  );
  assert.doesNotMatch(readme, /!\[Uses ONNX\]\([^)]*\.svg\)/);
  assert.match(readme, /\[the SVG badge\]\(media\/onnx-badge\.svg\)/);
  const badge = readFileSync(
    path.resolve(__dirname, "..", "media", "onnx-badge.png"),
  );
  assert.deepEqual(
    badge.subarray(0, 8),
    Buffer.from("89504e470d0a1a0a", "hex"),
  );
  assert.equal(badge.readUInt32BE(16), 88);
  assert.equal(badge.readUInt32BE(20), 22);
});

test("Windows checkouts preserve LF line endings without changing ONNX binaries", () => {
  const source = readFileSync(
    path.resolve(__dirname, "..", ".gitattributes"),
    "utf8",
  );
  assert.match(source, /^\* text=auto eol=lf$/m);
  assert.match(source, /^\*\.onnx binary$/m);
});

test("documentation failures open an issue with a link to the failed run", () => {
  assert.match(documentation, /needs: docs/);
  assert.match(
    documentation,
    /if: \$\{\{ always\(\) && needs\.docs\.result == 'failure' \}\}/,
  );
  assert.match(documentation, /permissions:\n      issues: write/);
  assert.match(documentation, /GH_TOKEN: \$\{\{ github\.token \}\}/);
  assert.match(documentation, /GH_REPO: \$\{\{ github\.repository \}\}/);
  assert.match(documentation, /\/actions\/runs\/\$\{\{ github\.run_id \}\}/);
  assert.match(
    documentation,
    /gh issue create --title "Documentation build failed"/,
  );
  assert.match(documentation, /--body ".*\$RUN_URL"/);
});
