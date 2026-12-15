"use client";

import { useState } from "react";
import { ChartFigure, PercentAxis } from "@/components/charts/ChartFigure";

export type ProbeRow = {
  variant: "pretrained" | "finetuned";
  layer: number;
  property: "length" | "depth" | "sentiment";
  accuracy: number;
  majority: number;
  control_accuracy: number;
  selectivity: number;
};

type Mode = "accuracy" | "selectivity";

export const PROPERTIES = [
  { id: "length", name: "Sentence length" },
  { id: "depth", name: "Parse depth" },
  { id: "sentiment", name: "Sentiment" },
] as const;
const PANELS = [
  { variant: "pretrained", title: "Pretrained", left: 40 },
  { variant: "finetuned", title: "Fine-tuned", left: 206 },
] as const;
const WIDTH = 144;
const y = (share: number) => 216 - share * 180;

/** Returns the marker of one property: a square, a triangle or a circle, so no colour is needed. */
function Marker({ property, x, cy }: { property: ProbeRow["property"]; x: number; cy: number }) {
  if (property === "length") return <rect x={x - 3.5} y={cy - 3.5} width="7" height="7" />;
  if (property === "depth") return <path d={`M${x} ${cy - 4.5}L${x + 4.5} ${cy + 3.5}H${x - 4.5}Z`} />;
  return <circle cx={x} cy={cy} r="3.5" />;
}

/** Returns the legend entry's marker, drawn the same way as on the chart. */
export function LegendMarker({ property }: { property: ProbeRow["property"] }) {
  return (
    <svg aria-hidden="true" viewBox="0 0 12 12" width="12" height="12" fill="currentColor">
      <Marker property={property} x={6} cy={6} />
    </svg>
  );
}

/** Returns the majority baselines, one dashed line each; baselines within 2 points share a label. */
function Baselines({ rows, left }: { rows: ProbeRow[]; left: number }) {
  const levels = PROPERTIES.map(({ id }) => ({ id, value: rows.find((row) => row.property === id)?.majority }))
    .filter((level): level is { id: ProbeRow["property"]; value: number } => level.value !== undefined)
    .sort((a, b) => b.value - a.value);
  const groups: { value: number; ids: ProbeRow["property"][] }[] = [];
  for (const level of levels) {
    const last = groups[groups.length - 1];
    if (last && last.value - level.value < 0.02) last.ids.push(level.id);
    else groups.push({ value: level.value, ids: [level.id] });
  }
  return (
    <>
      {levels.map((level) => (
        <line key={level.id} x1={left} x2={left + WIDTH} y1={y(level.value)} y2={y(level.value)}
          className="stroke-quiet" strokeDasharray="5 3" />
      ))}
      {groups.map((group) => (
        <g key={group.ids.join()} className="fill-quiet">
          <text x={left + WIDTH - 12 * group.ids.length - 2} y={y(group.value) + 12} textAnchor="end" fontSize="10">
            majority
          </text>
          {group.ids.map((id, index) => (
            <Marker key={id} property={id} x={left + WIDTH - 12 * (group.ids.length - index) + 6} cy={y(group.value) + 8} />
          ))}
        </g>
      ))}
    </>
  );
}

/** Returns the finding of the shown view, worked out from the rows. */
function finding(rows: ProbeRow[], mode: Mode, last: number): string {
  if (mode === "selectivity") {
    const positive = rows.every((row) => row.selectivity > 0);
    return positive
      ? "Every probe's accuracy is above the same probe's accuracy on shuffled labels, at every hidden state, in both models."
      : "Some probes are no more accurate than the same probe on shuffled labels.";
  }
  const at = (variant: ProbeRow["variant"]) =>
    rows.find((row) => row.variant === variant && row.layer === last && row.property === "sentiment")?.accuracy ?? 0;
  return at("finetuned") > at("pretrained")
    ? "At the last hidden state, sentiment is decoded more accurately from the fine-tuned model than from the pretrained one."
    : "At the last hidden state, sentiment is not decoded more accurately from the fine-tuned model than from the pretrained one.";
}

/** Returns the two probing panels, pretrained and fine-tuned, with the accuracy/selectivity switch. */
export function LayersChart({ rows }: { rows: ProbeRow[] }) {
  const [mode, setMode] = useState<Mode>("accuracy");
  const layers = [...new Set(rows.map((row) => row.layer))].sort((a, b) => a - b);
  const last = layers[layers.length - 1];
  const x = (left: number, layer: number) => left + 6 + (layer / last) * (WIDTH - 12);
  const value = (row: ProbeRow) => (mode === "accuracy" ? row.accuracy : row.selectivity);
  const button = "min-h-11 border border-ink px-4 text-small";

  return (
    <div className="flex flex-col gap-3">
      <div role="group" aria-label="Y-axis" className="flex flex-wrap gap-2">
        {(["accuracy", "selectivity"] as const).map((option) => (
          <button key={option} type="button" aria-pressed={mode === option} onClick={() => setMode(option)}
            className={`${button} ${mode === option ? "bg-ink font-semibold text-surface" : ""}`}>
            {option === "accuracy" ? "Accuracy" : "Selectivity"}
          </button>
        ))}
      </div>
      <p className="text-small">
        Selectivity is the probe’s accuracy minus its accuracy on a control task with shuffled labels. A high
        accuracy with low selectivity measures the probe more than the representation.
      </p>
      <ChartFigure width={360} height={268} finding={finding(rows, mode, last)} source="probing">
        <PercentAxis x1={PANELS[0].left} x2={PANELS[0].left + WIDTH} y={y} />
        {PANELS.map((panel) => {
          const panelRows = rows.filter((row) => row.variant === panel.variant);
          return (
            <g key={panel.variant}>
              {panel.left !== PANELS[0].left && [0, 0.25, 0.5, 0.75, 1].map((share) => (
                <line key={share} x1={panel.left} x2={panel.left + WIDTH} y1={y(share)} y2={y(share)} className="stroke-rule" />
              ))}
              <text x={panel.left + WIDTH / 2} y="20" textAnchor="middle" className="font-semibold">{panel.title}</text>
              {mode === "accuracy" ? (
                <Baselines rows={panelRows} left={panel.left} />
              ) : (
                <g className="fill-quiet">
                  <line x1={panel.left} x2={panel.left + WIDTH} y1={y(0)} y2={y(0)} className="stroke-quiet" strokeDasharray="5 3" />
                  <text x={panel.left + WIDTH} y={y(0) - 4} textAnchor="end" fontSize="10">control task</text>
                </g>
              )}
              {PROPERTIES.map(({ id }) => {
                const line = panelRows.filter((row) => row.property === id).sort((a, b) => a.layer - b.layer);
                return (
                  <g key={id}>
                    <polyline fill="none" strokeWidth="1.5" className="stroke-ink"
                      points={line.map((row) => `${x(panel.left, row.layer)},${y(value(row))}`).join(" ")} />
                    {line.map((row) => <Marker key={row.layer} property={id} x={x(panel.left, row.layer)} cy={y(value(row))} />)}
                  </g>
                );
              })}
              {layers.map((layer) => (
                <text key={layer} x={x(panel.left, layer)} y="232" textAnchor="middle" fontSize="11">
                  {layer === 0 ? "E" : layer}
                </text>
              ))}
            </g>
          );
        })}
        <text x="200" y="250" textAnchor="middle" fontSize="11">
          {`hidden state: E = embedding output, 1–${last} = transformer layers`}
        </text>
        <text x="200" y="265" textAnchor="middle" fontSize="11" className="fill-quiet">
          {mode === "accuracy" ? "probe accuracy" : "selectivity (accuracy minus control)"}
        </text>
      </ChartFigure>
      <ul className="flex flex-wrap gap-x-4 gap-y-1 text-small" aria-label="Legend">
        {PROPERTIES.map(({ id, name }) => (
          <li key={id} className="inline-flex items-center gap-1"><LegendMarker property={id} />{name}</li>
        ))}
        <li className="text-quiet">dashed: {mode === "accuracy" ? "majority-class baseline" : "control task (zero)"}</li>
      </ul>
    </div>
  );
}
