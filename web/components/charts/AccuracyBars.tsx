import type { AccuracyByVersion } from "@/lib/accuracy";
import { ChartFigure, PercentAxis } from "./ChartFigure";

const y = (share: number) => 200 - share * 180;

/** Returns grouped bars: one group per test set, one bar per model, error bars across seeds. */
export function AccuracyBars({ rows, finding }: { rows: AccuracyByVersion; finding: string }) {
  return (
    <ChartFigure width={360} height={254} finding={finding} source="metricsSummary">
      <defs>
        <pattern id="hatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
          <rect width="6" height="6" className="fill-learned" />
          <rect width="2" height="6" className="fill-surface" />
        </pattern>
      </defs>
      <PercentAxis x1={40} x2={356} y={y} />
      {(["original", "revised"] as const).map((version, group) => {
        const left = 52 + group * 156;
        const baseline = rows[version].engineered.baseline_majority_class;
        return (
          <g key={version}>
            {(["engineered", "learned"] as const).map((lens, index) => {
              const row = rows[version][lens];
              const x = left + index * 62;
              const spread = row.std_sample ?? 0;
              return (
                <g key={lens}>
                  <rect x={x} width="54" y={y(row.mean)} height={y(0) - y(row.mean)}
                    className={lens === "engineered" ? "fill-engineered" : undefined}
                    fill={lens === "learned" ? "url(#hatch)" : undefined} />
                  <path className="stroke-ink" strokeWidth="1.5"
                    d={`M${x + 27} ${y(row.mean + spread)}V${y(row.mean - spread)}M${x + 19} ${y(row.mean + spread)}h16M${x + 19} ${y(row.mean - spread)}h16`} />
                  <text x={x + 27} y="214" textAnchor="middle">{lens === "engineered" ? "Engineered" : "Learned"}</text>
                </g>
              );
            })}
            <line x1={left - 6} x2={left + 122} y1={y(baseline)} y2={y(baseline)} strokeWidth="2"
              className="stroke-ink" strokeDasharray="5 3" />
            <text x={left + 58} y="232" textAnchor="middle" className="font-semibold">{version} test set</text>
          </g>
        );
      })}
      <text x="356" y="250" textAnchor="end" className="fill-quiet">dashed: majority-class baseline</text>
    </ChartFigure>
  );
}
