import assert from "node:assert/strict";
import { test } from "node:test";
import { agreementWord, overlapFinding } from "./findings.ts";

test("agreement words", () => {
  assert.deepEqual([0.06, 0.22, 0.52, 0.7].map(agreementWord), ["hardly at all", "weakly", "moderately", "strongly"]);
});

test("overlap at or below chance is said, not hidden", () => {
  const row = (k: number, overlap: number) => ({ k, overlap, chance: 0.5 });
  assert.match(overlapFinding([row(10, 0.5), row(20, 0.4)]), /no more words than chance/);
  assert.match(overlapFinding([row(10, 0.5), row(50, 0.6)]), /only at k = 50\./);
  assert.match(overlapFinding([row(10, 0.9)]), /at every k/);
});
