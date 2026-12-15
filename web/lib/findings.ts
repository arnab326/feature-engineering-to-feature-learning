import type { TopK } from "./types.ts";

/** Returns a word for the strength of a rank correlation. The cut points, 0.3 and 0.6, are ours. */
export function agreementWord(rho: number): string {
  if (rho < 0.1) return "hardly at all";
  if (rho < 0.3) return "weakly";
  return rho < 0.6 ? "moderately" : "strongly";
}

/** Returns one sentence saying at which k the overlap is above chance. */
export function overlapFinding(topK: TopK[]): string {
  const measured = topK.filter((row) => row.chance !== null);
  const above = measured.filter((row) => row.overlap > row.chance!);
  if (measured.length === 0) return "No chance level was measured for these overlaps.";
  if (above.length === 0) return "The two top lists share no more words than chance would give at any k shown.";
  if (above.length === measured.length) return "The two top lists share more words than chance at every k shown.";
  return `The two top lists share more words than chance only at k = ${above.map((row) => row.k).join(", ")}.`;
}
