import type { TopK } from "@/lib/types";
import { ChartFigure, PercentAxis } from "./ChartFigure";

const y = (share: number) => 190 - share * 170;

/** Returns one overlap bar per k with its own labelled, dashed chance level. */
export function TopKBars({ rows, finding, source }: {
  rows: TopK[];
  finding: string;
  source: "rq4Sentiment" | "rq4AgNews";
}) {
  return (
    <ChartFigure width={360} height={216} finding={finding} source={source}>
      <PercentAxis x1={40} x2={356} y={y} />
      {rows.map((row, index) => {
        const x = 52 + index * 104;
        return (
          <g key={row.k}>
            <rect x={x} width="48" y={y(row.overlap)} height={y(0) - y(row.overlap)} className="fill-quiet" />
            {row.chance !== null && (
              <>
                <line x1={x - 6} x2={x + 92} y1={y(row.chance)} y2={y(row.chance)} strokeWidth="2"
                  className="stroke-ink" strokeDasharray="5 3" />
                <text x={x + 52} y={y(row.chance) - 4}>chance</text>
              </>
            )}
            <text x={x + 24} y="208" textAnchor="middle" className="font-semibold">top {row.k}</text>
          </g>
        );
      })}
    </ChartFigure>
  );
}
