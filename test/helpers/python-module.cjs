const { spawnSync } = require("node:child_process");

const python = process.platform === "win32" ? "python" : "python3";
const found = new Map();

/** Skip reason unless the optional Python module is installed; tests never install it. */
function skipWithoutPythonModule(name) {
  if (!found.has(name)) {
    const result = spawnSync(
      python,
      [
        "-c",
        "import importlib.util, sys; sys.exit(importlib.util.find_spec(sys.argv[1]) is None)",
        name,
      ],
      { stdio: "ignore" },
    );
    found.set(name, result.status === 0);
  }
  return found.get(name) ? false : `Python module '${name}' is not installed.`;
}

module.exports = { skipWithoutPythonModule };
