import type { ReactNode } from "react";
import sources from "@/lib/sources.json";

type Props = {
  width: number;
  height: number;
  /** One sentence stating what the chart shows; also its text alternative. */
  finding: string;
  source: keyof typeof sources;
  children: ReactNode;
};

/** Returns an SVG chart with its finding in words and a link to its results file. */
export function ChartFigure({ width, height, finding, source, children }: Props) {
  return (
    <figure className="flex w-full min-w-0 max-w-md flex-col gap-2">
      <svg role="img" aria-label={finding} viewBox={`0 0 ${width} ${height}`} fontSize="12"
        fill="currentColor" className="w-full">
        {children}
      </svg>
      <figcaption className="text-small">
        {finding}{" "}
        <a className="wrap-anywhere text-quiet" href={`/results/${sources[source]}`}>
          Source: results/{sources[source]}
        </a>
      </figcaption>
    </figure>
  );
}

/** Returns the horizontal grid and percentage labels of a 0 to 100% axis. */
export function PercentAxis({ x1, x2, y }: { x1: number; x2: number; y: (share: number) => number }) {
  return (
    <>
      {[0, 0.25, 0.5, 0.75, 1].map((share) => (
        <g key={share}>
          <line x1={x1} x2={x2} y1={y(share)} y2={y(share)} className="stroke-rule" />
          <text x={x1 - 4} y={y(share) + 4} textAnchor="end" className="fill-quiet">{share * 100}%</text>
        </g>
      ))}
    </>
  );
}
