const assert = require("node:assert/strict");
const { execFileSync, spawnSync } = require("node:child_process");
const { mkdtempSync, rmSync } = require("node:fs");
const { tmpdir } = require("node:os");
const path = require("node:path");
const { test } = require("node:test");

for (const script of ["install.sh", "start.sh"]) {
  test(
    `${script} validates arguments before running commands`,
    {
      skip: process.platform === "win32" && "Requires a POSIX environment",
    },
    (t) => {
      const bash = execFileSync("bash", ["-c", 'printf "%s" "$BASH"'], {
        encoding: "utf8",
      });
      const emptyPath = mkdtempSync(
        path.join(tmpdir(), "onnx viewer arguments "),
      );
      t.after(() => rmSync(emptyPath, { recursive: true, force: true }));
      const run = (args) => {
        const result = spawnSync(
          bash,
          [path.resolve(__dirname, "..", script), ...args],
          {
            cwd: emptyPath,
            env: { ...process.env, PATH: emptyPath },
            encoding: "utf8",
          },
        );
        assert.ifError(result.error);
        assert.equal(result.signal, null);
        return result;
      };

      for (const option of ["--help", "-h"]) {
        const result = run([option]);
        assert.equal(result.status, 0, result.stderr);
        assert.ok(
          result.stdout.includes(
            script === "start.sh"
              ? "Usage: start.sh [--local | --version VERSION] [--help]"
              : "Usage: install.sh [--local] [--help]",
          ),
        );
        assert.equal(result.stderr, "");
      }

      for (const args of [
        ["--unknown"],
        ["model.onnx"],
        [""],
        ["--help", "--unknown"],
        ["-h", "model.onnx"],
        ["--local", "--local"],
      ]) {
        const result = run(args);
        assert.equal(result.status, 2, JSON.stringify(args));
        assert.match(result.stderr, /^Unexpected argument:/);
        assert.match(result.stderr, /Usage:/);
        assert.equal(result.stdout, "");
        assert.doesNotMatch(
          result.stderr,
          /command not found|Required command/,
        );
      }

      if (script === "start.sh") {
        for (const args of [
          ["--version"],
          ["--version", ""],
          ["--version", "../0.2.11"],
          ["--version", "0.2.11;echo"],
          ["--version", "--local"],
          ["--local", "--version", "0.2.11"],
          ["--version", "0.2.11", "--local"],
        ]) {
          const result = run(args);
          assert.equal(result.status, 2, JSON.stringify(args));
          assert.doesNotMatch(
            result.stderr,
            /command not found|Required command/,
          );
        }
      }
    },
  );
}
