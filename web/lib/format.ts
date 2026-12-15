export type Format = "percent" | "correlation" | "count";

export const NOT_MEASURED = "not measured";

/** Returns the display text of a value; a missing value is never shown as zero. */
export function formatValue(value: number | null | undefined, format: Format): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return NOT_MEASURED;
  if (format === "percent") return `${(value * 100).toFixed(1)}%`;
  if (format === "correlation") return value.toFixed(2);
  return value.toLocaleString("en-GB", { maximumFractionDigits: 0 });
}
