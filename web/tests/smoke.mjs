#!/usr/bin/env node
/**
 * Headless Chromium/Chrome end-to-end smoke test for the built dist/ browser demo.
 *
 * Usage:
 *   NODE_PATH=/path/to/node_modules node web/tests/smoke.mjs [--dist dist] [--chrome /usr/bin/google-chrome] [--screenshots /tmp/shots]
 */

import assert from "node:assert/strict";
import fs from "node:fs";
import http from "node:http";
import { createRequire } from "node:module";
import path from "node:path";
import { fileURLToPath } from "node:url";

const require = createRequire(import.meta.url);
const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, "..", "..");

const MIME_TYPES = {
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".mjs": "text/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".svg": "image/svg+xml",
  ".png": "image/png",
  ".json": "application/json; charset=utf-8",
  ".xml": "application/xml; charset=utf-8",
  ".txt": "text/plain; charset=utf-8",
  ".wasm": "application/wasm",
  ".onnx": "application/octet-stream",
};

function parseArgs(argv) {
  const args = {
    dist: path.join(REPO_ROOT, "dist"),
    chrome: process.env.CHROME_PATH || "",
    screenshots: "",
  };
  for (let i = 0; i < argv.length; i += 1) {
    const flag = argv[i];
    const next = argv[i + 1];
    if (flag === "--dist" && next) {
      args.dist = path.resolve(next);
      i += 1;
    } else if (flag === "--chrome" && next) {
      args.chrome = next;
      i += 1;
    } else if (flag === "--screenshots" && next) {
      args.screenshots = path.resolve(next);
      i += 1;
    } else {
      throw new Error(`Unknown or incomplete argument: ${flag}`);
    }
  }
  return args;
}

function startStaticServer(rootDir) {
  return new Promise((resolve) => {
    const server = http.createServer((req, res) => {
      const reqUrl = new URL(req.url || "/", "http://127.0.0.1");
      let rel = decodeURIComponent(reqUrl.pathname);
      if (rel === "/") rel = "/index.html";
      const filePath = path.resolve(rootDir, `.${rel}`);
      if (!filePath.startsWith(rootDir) || !fs.existsSync(filePath) || fs.statSync(filePath).isDirectory()) {
        res.writeHead(404);
        res.end("Not found");
        return;
      }
      const ext = path.extname(filePath).toLowerCase();
      res.writeHead(200, { "Content-Type": MIME_TYPES[ext] || "application/octet-stream" });
      fs.createReadStream(filePath).pipe(res);
    });
    server.listen(0, "127.0.0.1", () => {
      const addr = server.address();
      resolve({ server, url: `http://127.0.0.1:${addr.port}/` });
    });
  });
}

async function waitForReady(page, preset, timeout = 30000) {
  await page.waitForFunction(
    (expected) => {
      const app = document.getElementById("app");
      return (
        app?.dataset.preset === expected &&
        app?.dataset.modelReady === "true" &&
        app?.dataset.status === "ready"
      );
    },
    preset,
    { timeout },
  );
  // Also wait until initial prior evaluation renders candidate moves.
  await page.waitForSelector(".candidate-btn", { timeout });
}

async function waitForMoves(page, expectedMoves, timeout = 30000) {
  await page.waitForFunction(
    (n) => {
      const app = document.getElementById("app");
      return Number(app?.dataset.moves) === n && app?.dataset.status !== "thinking";
    },
    expectedMoves,
    { timeout },
  );
}

async function assertNoHorizontalOverflow(page, label) {
  const { scrollWidth, clientWidth } = await page.evaluate(() => ({
    scrollWidth: document.documentElement.scrollWidth,
    clientWidth: document.documentElement.clientWidth,
  }));
  assert.ok(
    scrollWidth <= clientWidth + 1,
    `${label}: horizontal overflow detected (${scrollWidth} > ${clientWidth})`,
  );
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  assert.ok(fs.existsSync(path.join(args.dist, "index.html")), `Missing index.html in ${args.dist}`);

  const { chromium } = require("playwright-core");
  const { server, url } = await startStaticServer(args.dist);
  let browser;
  const consoleErrors = [];
  const pageErrors = [];
  const failedRequests = [];

  try {
    const launchOpts = { headless: true, args: ["--no-sandbox"] };
    if (args.chrome) launchOpts.executablePath = args.chrome;
    browser = await chromium.launch(launchOpts);

    const context = await browser.newContext({ viewport: { width: 1280, height: 860 } });
    const page = await context.newPage();

    page.on("console", (msg) => {
      if (msg.type() === "error") consoleErrors.push(msg.text());
    });
    page.on("pageerror", (err) => pageErrors.push(String(err)));
    page.on("requestfailed", (req) => {
      failedRequests.push(`${req.url()} (${req.failure()?.errorText})`);
    });

    await page.goto(url, { waitUntil: "domcontentloaded" });
    await waitForReady(page, "connect4");

    const c4HeatCount = await page.locator(".heatmap-cell").count();
    assert.ok(c4HeatCount >= 1, `Expected Connect4 heatmap cells, got ${c4HeatCount}`);
    assert.equal(await page.locator("#c4-policy-strip").isVisible(), true);
    const barBox = await page.locator(".cand-bar-fill").first().boundingBox();
    assert.ok(barBox && barBox.width > 10 && barBox.height >= 5, "Expected visible candidate bar");
    await assertNoHorizontalOverflow(page, "connect4 desktop");

    // Set fast simulation count for CI speed and play center column (col 3 -> 4th column).
    await page.selectOption("#sim-select", "24");
    await page.locator('[data-col="3"]').click();
    await waitForMoves(page, 2);

    // Check Undo reverts both AI and human moves.
    await page.click("#undo-btn");
    await waitForMoves(page, 0);

    // Play once more for screenshot and verify Hint runs.
    await page.locator('[data-col="3"]').click();
    await waitForMoves(page, 2);
    await page.click("#hint-btn");
    await page.waitForSelector(".hint-ring", { timeout: 20000 });
    const evalBadge = await page.locator("#eval-mode-badge").textContent();
    assert.match(evalBadge || "", /MCTS/, `Expected MCTS badge after Hint, got ${evalBadge}`);

    if (args.screenshots) {
      fs.mkdirSync(args.screenshots, { recursive: true });
      await page.screenshot({ path: path.join(args.screenshots, "connect4-desktop.png"), fullPage: true });
    }

    // Switch to Gomoku 9x9 and play E5 (row 4, col 4).
    await page.click('[data-preset-btn="gomoku_9_9"]');
    await waitForReady(page, "gomoku_9_9");
    assert.equal(await page.locator("#c4-policy-strip").isVisible(), false, "Connect4 strip must hide in Gomoku");
    const g9HeatCount = await page.locator(".heatmap-cell").count();
    assert.ok(g9HeatCount >= 1, `Expected Gomoku 9x9 heatmap cells, got ${g9HeatCount}`);
    await page.selectOption("#sim-select", "16");
    await page.locator('[data-row="4"][data-col="4"]').click();
    await waitForMoves(page, 2);
    if (args.screenshots) {
      await page.screenshot({ path: path.join(args.screenshots, "gomoku9-desktop.png"), fullPage: true });
    }

    // Toggle heatmap off and back on.
    await page.uncheck("#heatmap-toggle");
    assert.equal(await page.locator(".heatmap-cell").count(), 0);
    await page.check("#heatmap-toggle");

    // Switch to Gomoku 15x15 and play H8 (row 7, col 7) with 8 sims.
    await page.click('[data-preset-btn="gomoku_15_15"]');
    await waitForReady(page, "gomoku_15_15", 40000);
    await page.selectOption("#sim-select", "8");
    await page.locator('[data-row="7"][data-col="7"]').click();
    await waitForMoves(page, 2, 40000);
    if (args.screenshots) {
      await page.screenshot({ path: path.join(args.screenshots, "gomoku15-desktop.png"), fullPage: true });
    }

    // Mobile viewport overflow check.
    await page.setViewportSize({ width: 390, height: 844 });
    await page.waitForTimeout(100);
    await assertNoHorizontalOverflow(page, "gomoku15 mobile");
    await page.click('[data-preset-btn="connect4"]');
    await waitForReady(page, "connect4");
    await assertNoHorizontalOverflow(page, "connect4 mobile");
    if (args.screenshots) {
      await page.screenshot({ path: path.join(args.screenshots, "connect4-mobile.png"), fullPage: true });
    }

    // Verify SEO static files are served cleanly.
    for (const rel of ["robots.txt", "sitemap.xml", "llms.txt", "og.svg", "og.png", "models/manifest.json"]) {
      const resp = await page.request.get(new URL(rel, url).href);
      assert.equal(resp.status(), 200, `Expected HTTP 200 for ${rel}`);
    }

    assert.deepEqual(consoleErrors, [], `Console errors: ${consoleErrors.join(" | ")}`);
    assert.deepEqual(pageErrors, [], `Page errors: ${pageErrors.join(" | ")}`);
    assert.deepEqual(failedRequests, [], `Failed requests: ${failedRequests.join(" | ")}`);

    console.log("Headless browser smoke test passed (connect4, gomoku_9_9, gomoku_15_15, desktop + mobile).");
  } finally {
    if (browser) await browser.close();
    server.close();
  }
}

main().catch((err) => {
  console.error(err);
  process.exitCode = 1;
});
