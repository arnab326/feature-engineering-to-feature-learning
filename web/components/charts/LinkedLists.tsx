import type { Rq4Word } from "@/lib/types";
import { ChartFigure } from "./ChartFigure";

const rowY = (index: number) => 16 + index * 22;

/** Returns the two top-k word lists side by side, with a line joining each word found in both. */
export function LinkedLists({ words, k, finding, source }: {
  words: Rq4Word[];
  k: number;
  finding: string;
  source: "rq4Sentiment" | "rq4AgNews";
}) {
  const left = words.filter((word) => word.chi2_rank <= k).sort((a, b) => a.chi2_rank - b.chi2_rank);
  const right = words.filter((word) => word.attribution_rank <= k).sort((a, b) => a.attribution_rank - b.attribution_rank);
  const shared = new Set(left.filter((word) => word.attribution_rank <= k).map((word) => word.term));
  const style = (term: string) => (shared.has(term) ? "font-semibold underline" : "fill-quiet");
  return (
    <div className="max-w-md">
      <div className="grid grid-cols-2 gap-2 text-small">
        <p className="text-engineered">■ Highest chi-square</p>
        <p className="text-right text-learned">● Highest attribution</p>
      </div>
      <ChartFigure width={360} height={rowY(k)} finding={finding} source={source}>
        {left.map((word, index) => (
          <g key={word.term}>
            <text x="140" y={rowY(index)} textAnchor="end" className={style(word.term)}>{word.term}</text>
            {shared.has(word.term) && (
              <line x1="146" y1={rowY(index) - 4} x2="214" strokeWidth="1.5" className="stroke-ink"
                y2={rowY(right.findIndex((other) => other.term === word.term)) - 4} />
            )}
          </g>
        ))}
        {right.map((word, index) => (
          <text key={word.term} x="220" y={rowY(index)} className={style(word.term)}>{word.term}</text>
        ))}
      </ChartFigure>
      <p className="sr-only">
        Chi-square list: {left.map((word) => word.term).join(", ")}. Attribution list:{" "}
        {right.map((word) => word.term).join(", ")}. In both: {[...shared].join(", ")}.
      </p>
    </div>
  );
}
