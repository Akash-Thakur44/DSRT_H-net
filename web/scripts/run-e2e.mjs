import { spawn, spawnSync } from "node:child_process";
import http from "node:http";

const port = Number(process.env.PLAYWRIGHT_PORT || 3100);
const url = `http://127.0.0.1:${port}/`;

function waitForServer(timeoutMs = 30_000) {
  const start = Date.now();
  return new Promise((resolve, reject) => {
    const check = () => {
      const req = http.get(url, (res) => {
        res.resume();
        resolve();
      });
      req.on("error", () => {
        if (Date.now() - start > timeoutMs) {
          reject(new Error(`Timed out waiting for Next.js server at ${url}`));
          return;
        }
        setTimeout(check, 250);
      });
    };
    check();
  });
}

function killTree(pid) {
  if (!pid) return;
  if (process.platform === "win32") {
    spawnSync("taskkill", ["/PID", String(pid), "/T", "/F"], { stdio: "ignore" });
  } else {
    try {
      process.kill(-pid, "SIGTERM");
    } catch {
      // ignore
    }
  }
}

const server = spawn(process.execPath, ["./node_modules/next/dist/bin/next", "start", "-p", String(port)], {
  stdio: "ignore",
  detached: process.platform !== "win32",
  env: { ...process.env },
});

let exitCode = 1;
try {
  await waitForServer();
  const res = spawnSync(
    process.execPath,
    ["./node_modules/@playwright/test/cli.js", "test", ...process.argv.slice(2)],
    {
      stdio: "inherit",
      env: { ...process.env, E2E_EXTERNAL_SERVER: "1", PLAYWRIGHT_PORT: String(port) },
    },
  );
  exitCode = res.status ?? 1;
} finally {
  killTree(server.pid);
}

process.exit(exitCode);
