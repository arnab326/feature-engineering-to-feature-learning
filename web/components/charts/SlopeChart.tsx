import type { AccuracyByVersion } from "@/lib/accuracy";
import { ChartFigure, PercentAxis } from "./ChartFigure";

const y = (share: number) => 210 - share * 190;
const X = { original: 80, revised: 240 };

/** Returns one line per pipeline from the original to the revised test set. */
export function SlopeChart({ rows, finding }: { rows: AccuracyByVersion; finding: string }) {
  const baseline = (version: "original" | "revised") => y(rows[version].engineered.baseline_majority_class);
  return (
    <ChartFigure width={360} height={250} finding={finding} source="metricsSummary">
      <PercentAxis x1={40} x2={290} y={y} />
      <line x1={X.original} x2={X.revised} y1={baseline("original")} y2={baseline("revised")}
        strokeDasharray="5 3" strokeWidth="2" className="stroke-ink" />
      <text x={(X.original + X.revised) / 2} y={baseline("original") + 16} textAnchor="middle" className="fill-quiet">
        majority-class baseline
      </text>
      {(["engineered", "learned"] as const).map((lens) => {
        const from = y(rows.original[lens].mean);
        const to = y(rows.revised[lens].mean);
        const fill = lens === "engineered" ? "fill-engineered" : "fill-learned";
        return (
          <g key={lens}>
            <line x1={X.original} x2={X.revised} y1={from} y2={to} strokeWidth="2.5"
              className={lens === "engineered" ? "stroke-engineered" : "stroke-learned"} />
            {([[X.original, from], [X.revised, to]] as const).map(([cx, cy]) =>
              lens === "engineered"
                ? <rect key={cx} x={cx - 5} y={cy - 5} width="10" height="10" className={fill} />
                : <circle key={cx} cx={cx} cy={cy} r="5.5" className={fill} />,
            )}
            <text x={X.revised + 12} y={to + 4} className={`${fill} font-semibold`}>
              {lens === "engineered" ? "Engineered" : "Learned"}
            </text>
          </g>
        );
      })}
      {(["original", "revised"] as const).map((version) => (
        <text key={version} x={X[version]} y="234" textAnchor="middle" className="font-semibold">{version}</text>
      ))}
    </ChartFigure>
  );
}
