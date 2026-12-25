#!/usr/bin/env node
/**
 * Assemble the static browser demo bundle into dist/ without any build dependencies.
 *
 * Usage:
 *   node web/build.mjs [--out dist] [--models-dir dist/models] [--ort-dir path/to/ort/dist] [--og-png path/to/og.png]
 */

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const WEB_DIR = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(WEB_DIR, "..");

const STATIC_FILES = [
  "index.html",
  "styles.css",
  "engine.js",
  "app.js",
  "favicon.svg",
  "og.svg",
  "robots.txt",
  "sitemap.xml",
  "llms.txt",
];

const ORT_WASM_FILES = [
  "ort.wasm.min.mjs",
  "ort-wasm-simd-threaded.mjs",
  "ort-wasm-simd-threaded.wasm",
];

function parseArgs(argv) {
  const args = {
    out: path.join(REPO_ROOT, "dist"),
    modelsDir: null,
    ortDir: null,
    ogPng: null,
  };
  for (let i = 0; i < argv.length; i += 1) {
    const flag = argv[i];
    const next = argv[i + 1];
    if (flag === "--out" && next) {
      args.out = path.resolve(next);
      i += 1;
    } else if (flag === "--models-dir" && next) {
      args.modelsDir = path.resolve(next);
      i += 1;
    } else if (flag === "--ort-dir" && next) {
      args.ortDir = path.resolve(next);
      i += 1;
    } else if (flag === "--og-png" && next) {
      args.ogPng = path.resolve(next);
      i += 1;
    } else {
      throw new Error(`Unknown or incomplete argument: ${flag}`);
    }
  }
  return args;
}

function copyIfDifferent(src, dest) {
  if (path.resolve(src) === path.resolve(dest)) return;
  fs.mkdirSync(path.dirname(dest), { recursive: true });
  fs.copyFileSync(src, dest);
}

function main() {
  const args = parseArgs(process.argv.slice(2));
  fs.mkdirSync(args.out, { recursive: true });

  for (const rel of STATIC_FILES) {
    const src = path.join(WEB_DIR, rel);
    if (!fs.existsSync(src)) {
      throw new Error(`Missing required static asset: ${src}`);
    }
    copyIfDifferent(src, path.join(args.out, rel));
  }

  // Ensure GitHub Pages serves static files without Jekyll processing.
  fs.writeFileSync(path.join(args.out, ".nojekyll"), "");

  if (args.modelsDir) {
    const destModels = path.join(args.out, "models");
    fs.mkdirSync(destModels, { recursive: true });
    for (const entry of fs.readdirSync(args.modelsDir)) {
      if (entry.endsWith(".onnx") || entry === "manifest.json") {
        copyIfDifferent(
          path.join(args.modelsDir, entry),
          path.join(destModels, entry),
        );
      }
    }
  }

  if (args.ortDir) {
    const destOrt = path.join(args.out, "vendor", "ort");
    fs.mkdirSync(destOrt, { recursive: true });
    for (const file of ORT_WASM_FILES) {
      const src = path.join(args.ortDir, file);
      if (!fs.existsSync(src)) {
        throw new Error(`Missing ORT runtime file: ${src}`);
      }
      copyIfDifferent(src, path.join(destOrt, file));
    }
  }

  if (args.ogPng) {
    if (!fs.existsSync(args.ogPng)) {
      throw new Error(`Missing OG PNG file: ${args.ogPng}`);
    }
    copyIfDifferent(args.ogPng, path.join(args.out, "og.png"));
  }

  console.log(`Assembled static demo in ${args.out}`);
}

main();
