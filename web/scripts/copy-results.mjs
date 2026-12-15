// Copies the results files that cards link to into public/, so the links work on the static site.
// Only the files listed in lib/sources.json are published.
import { copyFileSync, mkdirSync, readFileSync } from "node:fs";

const root = new URL("..", import.meta.url);
const sources = JSON.parse(readFileSync(new URL("lib/sources.json", root), "utf-8"));
mkdirSync(new URL("public/results/", root), { recursive: true });
for (const file of Object.values(sources)) {
  copyFileSync(new URL(`../results/${file}`, root), new URL(`public/results/${file}`, root));
}
