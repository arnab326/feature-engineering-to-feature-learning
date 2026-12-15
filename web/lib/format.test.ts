import assert from "node:assert/strict";
import { test } from "node:test";
import { formatValue, NOT_MEASURED } from "./format.ts";

test("a missing value is not measured, never zero", () => {
  for (const missing of [null, undefined, Number.NaN]) {
    assert.equal(formatValue(missing, "percent"), NOT_MEASURED);
    assert.equal(formatValue(missing, "count"), NOT_MEASURED);
  }
});

test("a measured zero is shown as zero", () => {
  assert.equal(formatValue(0, "percent"), "0.0%");
  assert.equal(formatValue(0, "count"), "0");
});

test("each format", () => {
  assert.equal(formatValue(0.5, "percent"), "50.0%");
  assert.equal(formatValue(-0.5, "correlation"), "-0.50");
  assert.equal(formatValue(1500, "count"), "1,500");
});
