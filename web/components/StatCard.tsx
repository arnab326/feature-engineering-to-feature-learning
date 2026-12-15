import sources from "@/lib/sources.json";
import { formatValue, type Format } from "@/lib/format";
import { LensMark, type Lens } from "./LensMark";

type Maybe = number | null | undefined;

/** What sits under the value. It is required, so leaving out a baseline has to be said out loud. */
export type Beneath =
  | { kind: "interval"; label: string; low: Maybe; high: Maybe }
  | { kind: "baseline"; label: string; value: Maybe; format?: Format }
  | { kind: "none"; reason: string };

type Props = {
  label: string;
  value: Maybe;
  format: Format;
  beneath: Beneath | Beneath[];
  source: keyof typeof sources;
  lens?: Lens;
};

function beneathText(beneath: Beneath, format: Format): string {
  if (beneath.kind === "none") return beneath.reason;
  if (beneath.kind === "baseline") {
    return `${beneath.label}: ${formatValue(beneath.value, beneath.format ?? format)}`;
  }
  return `${beneath.label}: ${formatValue(beneath.low, format)} to ${formatValue(beneath.high, format)}`;
}

/** Returns the one card every number on the site is shown in. */
export function StatCard({ label, value, format, beneath, source, lens }: Props) {
  const file = sources[source];
  const border =
    lens === "engineered" ? "border-l-4 border-l-engineered"
    : lens === "learned" ? "border-l-4 border-l-learned border-double"
    : "";
  return (
    <figure className={`flex min-w-0 flex-col gap-1 border border-rule p-4 ${border}`}>
      {lens && <LensMark lens={lens} />}
      <figcaption className="text-small text-quiet">{label}</figcaption>
      <p className="text-heading font-semibold tabular-nums">{formatValue(value, format)}</p>
      {[beneath].flat().map((line) => (
        <p key={beneathText(line, format)} className="text-small tabular-nums">{beneathText(line, format)}</p>
      ))}
      <a className="mt-2 text-small wrap-anywhere text-quiet" href={`/results/${file}`}>
        Source: results/{file}
      </a>
    </figure>
  );
}
