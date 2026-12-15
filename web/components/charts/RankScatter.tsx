import type { Rq4Word } from "@/lib/types";
import { ChartFigure } from "./ChartFigure";

/** Returns each shared word at its chi-square rank and its attribution rank. */
export function RankScatter({ words, finding, source }: {
  words: Rq4Word[];
  finding: string;
  source: "rq4Sentiment" | "rq4AgNews";
}) {
  const last = words.length;
  const at = (rank: number) => ((rank - 1) / (last - 1)) * 300;
  return (
    <ChartFigure width={360} height={350} finding={finding} source={source}>
      <g transform="translate(44 14)">
        <rect width="300" height="300" fill="none" className="stroke-rule" />
        <line x1="0" y1="0" x2="300" y2="300" className="stroke-quiet" />
        <text x="292" y="284" textAnchor="end" className="fill-quiet" transform="rotate(45 292 284)">same rank</text>
        {words.map((word) => (
          <circle key={word.term} cx={at(word.chi2_rank)} cy={at(word.attribution_rank)} r="3">
            <title>{word.term}</title>
          </circle>
        ))}
        <text x="-6" y="8" textAnchor="end">1</text>
        <text x="-6" y="300" textAnchor="end">{last}</text>
        <text x="0" y="316">1</text>
        <text x="300" y="316" textAnchor="end">{last}</text>
        <text x="150" y="330" textAnchor="middle">chi-square rank</text>
        <text x="-24" y="150" textAnchor="middle" transform="rotate(-90 -24 150)">attribution rank</text>
      </g>
    </ChartFigure>
  );
}
