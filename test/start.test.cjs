const assert = require("node:assert/strict");
const { execFileSync, spawnSync } = require("node:child_process");
const {
  copyFileSync,
  existsSync,
  mkdirSync,
  mkdtempSync,
  writeFileSync,
  readFileSync,
  rmSync,
} = require("node:fs");
const path = require("node:path");
const { test } = require("node:test");
const { format } = require("prettier");

const root = path.resolve(__dirname, "..");

function createProject(t) {
  mkdirSync(path.join(root, "build"), { recursive: true });
  const temporary = mkdtempSync(path.join(root, "build", "shell launch "));
  t.after(() => rmSync(temporary, { recursive: true, force: true }));
  const project = path.join(temporary, "viewer");
  mkdirSync(path.join(project, "scripts"), { recursive: true });
  for (const script of ["start.sh", "install.sh", "scripts/local-sdks.sh"]) {
    copyFileSync(path.join(root, script), path.join(project, script));
  }
  for (const sdk of ["onnx-light", "onnx-light-cpu"]) {
    mkdirSync(path.join(temporary, sdk));
    writeFileSync(path.join(temporary, sdk, "CMakeLists.txt"), "");
  }
  mkdirSync(path.join(project, "node_modules/cmake-js/bin"), {
    recursive: true,
  });
  writeFileSync(path.join(project, "node_modules/cmake-js/bin/cmake-js"), "");
  mkdirSync(path.join(project, "node_modules/node-addon-api"));
  writeFileSync(path.join(project, "node_modules/node-addon-api/napi.h"), "");
  const bin = path.join(temporary, "bin");
  mkdirSync(bin);
  const commandsFile = path.join(temporary, "commands.jsonl");
  for (const command of ["npm", "cmake", "vsce", "code"]) {
    writeFileSync(
      path.join(bin, command),
      `#!${process.execPath}
require("node:fs").appendFileSync(process.env.COMMANDS_FILE, JSON.stringify({
  command: ${JSON.stringify(command)},
  args: process.argv.slice(2),
  localSdk: process.env.ONNX_LIGHT_VIEWER_USE_LOCAL_SDK,
  sdkVersion: process.env.ONNX_LIGHT_VIEWER_SDK_VERSION,
}) + "\\n");
`,
      { mode: 0o755 },
    );
  }
  mkdirSync(path.join(project, "node_modules/.bin"));
  copyFileSync(
    path.join(bin, "vsce"),
    path.join(project, "node_modules/.bin/vsce"),
  );
  return {
    temporary,
    project,
    bin,
    commandsFile,
    env: {
      ...process.env,
      PATH: [bin, process.env.PATH].join(path.delimiter),
      COMMANDS_FILE: commandsFile,
      CODE: path.join(bin, "code"),
    },
  };
}

for (const mode of ["pinned", "local", "release"]) {
  test(`the launcher bypasses the remote CLI and forces the developed ONNX editor with ${mode} SDKs`, async (t) => {
    if (process.platform === "win32") {
      t.skip("The shell launcher requires a POSIX environment");
      return;
    }
    const { temporary, project, bin, commandsFile, env } = createProject(t);
    const local = mode === "local";
    const sdkVersion = mode === "release" ? "0.2.11" : undefined;
    if (!local) {
      rmSync(path.join(temporary, "onnx-light", "CMakeLists.txt"));
      rmSync(path.join(temporary, "onnx-light-cpu", "CMakeLists.txt"));
    }
    const argumentsFile = path.join(temporary, "arguments.json");
    const remoteBin = path.join(temporary, "remote-cli");
    const desktopBin = path.join(temporary, "desktop bin");
    mkdirSync(remoteBin);
    mkdirSync(desktopBin);
    writeFileSync(
      path.join(remoteBin, "code"),
      "#!/bin/sh\nprintf 'The remote CLI must not be used\\n' >&2\nexit 1\n",
      { mode: 0o755 },
    );
    writeFileSync(
      path.join(desktopBin, "code"),
      `#!${process.execPath}
require("node:fs").writeFileSync(process.env.LAUNCH_ARGUMENTS_FILE, JSON.stringify({
  args: process.argv.slice(2),
  ipcHook: process.env.VSCODE_IPC_HOOK_CLI ?? null,
}));
`,
      { mode: 0o755 },
    );
    execFileSync(
      "bash",
      [
        path.join(project, "start.sh"),
        ...(local ? ["--local"] : sdkVersion ? ["--version", sdkVersion] : []),
      ],
      {
        cwd: temporary,
        env: {
          ...env,
          PATH: [remoteBin, desktopBin, bin, process.env.PATH].join(
            path.delimiter,
          ),
          ONNX_LIGHT_VIEWER_USE_LOCAL_SDK: "1",
          ONNX_LIGHT_VIEWER_SDK_VERSION: "0.2.8",
          VSCODE_IPC_HOOK_CLI: "/unused/test-vscode.sock",
          LAUNCH_ARGUMENTS_FILE: argumentsFile,
        },
        stdio: "pipe",
      },
    );
    const launch = JSON.parse(readFileSync(argumentsFile, "utf8"));
    assert.equal(launch.ipcHook, null);
    const workspacePath = path.join(
      project,
      ".vscode",
      "development.code-workspace",
    );
    assert.deepEqual(launch.args, [
      "--new-window",
      "--disable-extensions",
      `--extensionDevelopmentPath=${project}`,
      workspacePath,
      path.join(project, "test", "models", "relu.onnx"),
    ]);
    assert.deepEqual(
      readFileSync(commandsFile, "utf8").trim().split("\n").map(JSON.parse),
      [
        {
          command: "npm",
          args: ["run", "compile"],
          ...(local ? { localSdk: "1" } : {}),
          ...(sdkVersion ? { sdkVersion } : {}),
        },
      ],
    );
    const workspace = JSON.parse(
      await format(
        readFileSync(
          path.join(root, ".vscode/development.code-workspace"),
          "utf8",
        ),
        {
          parser: "json-stringify",
        },
      ),
    );
    const manifest = JSON.parse(
      readFileSync(path.join(root, "package.json"), "utf8"),
    );
    assert.equal(
      workspace.settings["workbench.editorAssociations"]["*.onnx"],
      manifest.contributes.customEditors[0].viewType,
    );
  });
}

for (const script of ["start.sh", "install.sh"]) {
  for (const sdk of ["onnx-light", "onnx-light-cpu"]) {
    test(
      `${script} fails before executing tools when ${sdk} is missing`,
      {
        skip: process.platform === "win32" && "Requires a POSIX environment",
      },
      (t) => {
        const { temporary, project, commandsFile, env } = createProject(t);
        rmSync(path.join(temporary, sdk, "CMakeLists.txt"));
        const result = spawnSync(
          "bash",
          [path.join(project, script), "--local"],
          {
            cwd: temporary,
            env,
            encoding: "utf8",
          },
        );
        assert.ifError(result.error);
        assert.equal(result.status, 1);
        assert.match(result.stderr, /Required local SDK not found:/);
        assert.ok(result.stderr.includes(sdk));
        assert.equal(existsSync(commandsFile), false);
      },
    );
  }
}

for (const local of [false, true]) {
  test(
    `the installer packages with ${local ? "local" : "pinned"} SDKs`,
    {
      skip: process.platform === "win32" && "Requires a POSIX environment",
    },
    (t) => {
      const { temporary, project, commandsFile, env } = createProject(t);
      if (!local) {
        rmSync(path.join(temporary, "onnx-light", "CMakeLists.txt"));
        rmSync(path.join(temporary, "onnx-light-cpu", "CMakeLists.txt"));
      }
      execFileSync(
        "bash",
        [path.join(project, "install.sh"), ...(local ? ["--local"] : [])],
        {
          cwd: temporary,
          env: {
            ...env,
            ONNX_LIGHT_VIEWER_USE_LOCAL_SDK: "1",
            ONNX_LIGHT_VIEWER_SDK_VERSION: "0.2.11",
          },
          stdio: "pipe",
        },
      );
      const commands = readFileSync(commandsFile, "utf8")
        .trim()
        .split("\n")
        .map(JSON.parse);
      const target = `${process.platform}-${process.arch}`;
      const asset = path.join(
        project,
        "build",
        `onnx-light-viewer-${target}.vsix`,
      );
      assert.deepEqual(commands, [
        {
          command: "vsce",
          args: ["package", "--target", target, "--out", asset],
          ...(local ? { localSdk: "1" } : {}),
        },
        {
          command: "code",
          args: ["--install-extension", asset, "--force"],
          ...(local ? { localSdk: "1" } : {}),
        },
      ]);
    },
  );
}
