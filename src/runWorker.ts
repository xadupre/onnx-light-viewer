import { spawn, type ChildProcessWithoutNullStreams } from "node:child_process";
import { resolve } from "node:path";
import { terminateExport } from "./export";

/** One JSON-line worker per session owner, with serialized requests. */
export class RunWorker {
  private child?: ChildProcessWithoutNullStreams;
  private closed: Promise<void> = Promise.resolve();
  private closing?: Promise<void>;
  private needsClose = false;
  private key?: string;
  private pending?: {
    progress: (value: string) => void;
    resolve: () => void;
    reject: (error: Error) => void;
  };

  constructor(private readonly reportError: (error: Error) => void) {}

  get alive(): boolean {
    return (
      this.child !== undefined &&
      this.child.exitCode === null &&
      this.child.signalCode === null
    );
  }

  private start(): void {
    const child = spawn(
      process.execPath,
      [resolve(__dirname, "..", "media", "run_model.cjs"), "--worker"],
      {
        env: { ...process.env, ELECTRON_RUN_AS_NODE: "1" },
        stdio: ["pipe", "pipe", "pipe"],
        detached: process.platform !== "win32",
      },
    );
    this.child = child;
    let pending = "";
    let output = "";
    let timer: ReturnType<typeof setTimeout> | undefined;
    const flush = () => {
      timer = undefined;
      this.pending?.progress(output);
    };
    const log = (chunk: string) => {
      if (this.child !== child || this.needsClose) return;
      output = (output + chunk).slice(-65536);
      if (!timer) timer = setTimeout(flush, 100);
    };
    const fail = (error: Error) => {
      if (this.child !== child || this.needsClose) return;
      if (this.pending) this.pending.reject(error);
      else if (this.child === child) this.reportError(error);
    };
    child.stdout.setEncoding("utf8");
    child.stderr.setEncoding("utf8");
    child.stderr.on("data", log);
    child.stdin.on("error", fail);
    child.stdout.on("data", (chunk: string) => {
      if (this.child !== child || this.needsClose) return;
      try {
        pending += chunk;
        let newline: number;
        while ((newline = pending.indexOf("\n")) !== -1) {
          const line = pending.slice(0, newline);
          pending = pending.slice(newline + 1);
          const marker = line.indexOf("\x1e");
          if (marker === -1) {
            log(line + "\n");
            continue;
          }
          if (marker) log(line.slice(0, marker));
          const event: unknown = JSON.parse(line.slice(marker + 1));
          if (!event || typeof event !== "object" || !("type" in event))
            throw new Error("Invalid onnx-light worker event.");
          if (event.type === "done") {
            if (timer) clearTimeout(timer);
            flush();
            this.pending?.resolve();
            this.pending = undefined;
            output = "";
          } else if (event.type === "error") {
            if (timer) clearTimeout(timer);
            flush();
            throw new Error(
              "error" in event && typeof event.error === "string"
                ? event.error
                : "The onnx-light worker failed.",
            );
          } else {
            throw new Error("Unexpected onnx-light worker event.");
          }
        }
        if (pending.length > 1_000_000)
          throw new Error("The worker returned an oversized event.");
      } catch (error) {
        fail(error instanceof Error ? error : new Error(String(error)));
      }
    });
    child.once("error", fail);
    this.closed = new Promise((resolve) => {
      child.once("close", (code, signal) => {
        if (timer) clearTimeout(timer);
        // A closing process group can still have live descendants after stdio closes.
        if (this.child === child && !this.needsClose) {
          fail(
            new Error(
              `The onnx-light worker exited (${signal ?? code}).\n${output}`,
            ),
          );
          this.pending = undefined;
          if (!this.needsClose) this.child = undefined;
        }
        resolve();
      });
    });
  }

  async run(
    input: string,
    key: string,
    signal: AbortSignal,
    progress: (output: string) => void,
  ): Promise<void> {
    if (this.closing) await this.closing;
    signal.throwIfAborted();
    if (this.needsClose || (this.child && this.key !== key)) await this.close();
    signal.throwIfAborted();
    if (this.pending)
      throw new Error("An onnx-light run is already in progress.");
    if (!this.child) this.start();
    this.key = key;
    const child = this.child!;
    let abort: () => void = () => {};
    try {
      await new Promise<void>((resolve, reject) => {
        this.pending = { resolve, reject, progress };
        abort = () =>
          reject(
            new DOMException("The onnx-light run was cancelled.", "AbortError"),
          );
        signal.addEventListener("abort", abort, { once: true });
        if (signal.aborted) abort();
        else child.stdin.write(JSON.stringify({ input }) + "\n");
      });
    } catch (error) {
      if (this.child === child) await this.close();
      throw error;
    } finally {
      signal.removeEventListener("abort", abort);
    }
  }

  close(): Promise<void> {
    if (this.closing) return this.closing;
    const child = this.child;
    if (!child) return Promise.resolve();
    const closed = this.closed;
    const running = this.pending;
    const force = this.needsClose || running !== undefined;
    this.needsClose = true;
    this.pending = undefined;
    running?.reject(
      new DOMException("The onnx-light session was released.", "AbortError"),
    );
    this.closing = (async () => {
      if (force) {
        await terminateExport(child);
      } else {
        child.stdin.end();
        let timer: ReturnType<typeof setTimeout> | undefined;
        const timedOut = await Promise.race([
          closed.then(() => false),
          new Promise<boolean>((resolve) => {
            timer = setTimeout(() => resolve(true), 2000);
          }),
        ]);
        if (timer) clearTimeout(timer);
        if (timedOut) await terminateExport(child);
      }
      await closed;
      if (this.child === child) {
        this.child = undefined;
        this.needsClose = false;
      }
    })().finally(() => {
      this.closing = undefined;
    });
    return this.closing;
  }
}
