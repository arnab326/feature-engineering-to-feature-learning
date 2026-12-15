"use client";

import { useState } from "react";
import { StatCard } from "@/components/StatCard";
import { formatValue } from "@/lib/format";

export type Concept = {
  name: string | null;
  id: number;
  n_active: number;
  dominant_class: string | null;
  dominant_class_share?: number;
  flip_rate: number | null;
  flip_rate_baseline_random_latent: number | null;
  concept_sim: number | null;
  concept_sim_baseline_random_documents: number | null;
  chi2_overlap: number | null;
  chi2_overlap_baseline_chance: number | null;
  chi2_overlap_baseline_other_classes: number | null;
  enriched_words: { word: string }[];
  examples: { id: number; predicted: number; gold: number; text: string }[];
};

export type ExplorerRun = { name: string; title: string; concepts: Concept[] };

type Props = {
  runs: ExplorerRun[];
  classes: string[];
  labels: Record<string, string>;
  /** Each class's share of the test set by true label: the baseline of the dominant-class share. */
  testShare: Record<string, number>;
};

const button = "min-h-11 border border-ink px-3 text-small";

/** Returns the χ² badge: the overlap always beside its chance level. */
function Badge({ concept }: { concept: Concept }) {
  return (
    <p className="self-start border border-ink px-2 py-1 text-small font-semibold tabular-nums">
      χ² overlap {formatValue(concept.chi2_overlap, "percent")}
      <span className="font-normal"> · chance {formatValue(concept.chi2_overlap_baseline_chance, "percent")}</span>
    </p>
  );
}

/** Returns one concept card: label, class, badge and five words first; metrics and examples on request. */
function Card({ concept, labels, testShare }: { concept: Concept; labels: Props["labels"]; testShare: Props["testShare"] }) {
  const words = concept.enriched_words.map((entry) => entry.word);
  const cls = concept.dominant_class ?? "";
  return (
    <li className="flex min-w-0 flex-col gap-3 border border-rule p-4">
      <p className="text-small text-quiet">
        Concept {concept.id} · mostly <strong className="text-ink">{cls}</strong>
      </p>
      <h4 className="font-semibold">
        {concept.name ?? "Unnamed"}
        <span className="ml-2 text-small font-normal text-quiet">(label written by Claude)</span>
      </h4>
      <Badge concept={concept} />
      <p className="text-small">
        <span className="text-quiet">Top words: </span>
        {words.slice(0, 5).join(" · ")}
      </p>
      <details className="text-small">
        <summary className="cursor-pointer py-2">Metrics and examples</summary>
        <div className="flex flex-col gap-4 pt-2">
          <p><span className="text-quiet">All {words.length} enriched words, highest log-odds first: </span>{words.join(" · ")}</p>
          <div className="grid gap-3">
            <StatCard label="Documents where the concept is active" value={concept.n_active} format="count"
              source="concepts" beneath={{ kind: "none", reason: "A count, so it has no baseline" }} />
            <StatCard label={`Share of those documents predicted ${cls}`} value={concept.dominant_class_share}
              format="percent" source="concepts"
              beneath={{ kind: "baseline", label: `Share of the test set whose true class is ${cls}`, value: testShare[cls] }} />
            <StatCard label="Conditional flip rate: predictions changed when the concept is removed" value={concept.flip_rate}
              format="percent" source="concepts"
              beneath={{ kind: "baseline", label: "Removing a random active latent", value: concept.flip_rate_baseline_random_latent }} />
            <StatCard label="ConceptSim: similarity of the activating documents" value={concept.concept_sim}
              format="correlation" source="concepts"
              beneath={{ kind: "baseline", label: "Random documents", value: concept.concept_sim_baseline_random_documents }} />
            <StatCard label={`χ² overlap: enriched words among the ${cls} chi-square words`} value={concept.chi2_overlap}
              format="percent" source="concepts"
              beneath={[
                { kind: "baseline", label: "Chance", value: concept.chi2_overlap_baseline_chance },
                { kind: "baseline", label: "Other classes’ chi-square words", value: concept.chi2_overlap_baseline_other_classes },
              ]} />
          </div>
          <div>
            <p className="font-semibold">Documents where it is most active</p>
            <ol className="mt-2 flex flex-col gap-3">
              {concept.examples.slice(0, 5).map((example) => (
                <li key={example.id} className="border-l-2 border-rule pl-3">
                  <p className="text-quiet">
                    predicted {labels[example.predicted]} · true {labels[example.gold]}
                  </p>
                  <p>{example.text}</p>
                </li>
              ))}
            </ol>
          </div>
        </div>
      </details>
    </li>
  );
}

/** Returns the run switch, the class filter and the cards; never-active concepts are listed in one line. */
export function ConceptExplorer({ runs, classes, labels, testShare }: Props) {
  const [runName, setRunName] = useState(runs[0].name);
  const [cls, setCls] = useState<string>("all");
  const run = runs.find((r) => r.name === runName) ?? runs[0];
  const active = run.concepts.filter((c) => c.n_active > 0);
  const never = run.concepts.filter((c) => c.n_active === 0);
  const shown = active.filter((c) => cls === "all" || c.dominant_class === cls);
  const count = (name: string) => active.filter((c) => name === "all" || c.dominant_class === name).length;

  return (
    <div className="flex flex-col gap-4">
      <div role="group" aria-label="Autoencoder" className="flex flex-wrap gap-2">
        {runs.map((r) => (
          <button key={r.name} type="button" aria-pressed={r.name === run.name} onClick={() => setRunName(r.name)}
            className={`${button} ${r.name === run.name ? "bg-ink font-semibold text-surface" : ""}`}>
            {r.title}
          </button>
        ))}
      </div>
      <div role="group" aria-label="Filter by the class most of the concept’s documents are predicted as" className="flex flex-wrap gap-2">
        {["all", ...classes].map((name) => (
          <button key={name} type="button" aria-pressed={name === cls} onClick={() => setCls(name)}
            className={`${button} ${name === cls ? "font-semibold underline" : "text-quiet"}`}>
            {name} ({count(name)})
          </button>
        ))}
      </div>
      <p role="status" className="text-small text-quiet">
        Showing {shown.length} of {active.length} active concepts.
      </p>
      <ul className="grid gap-4 sm:grid-cols-2">
        {shown.map((concept) => <Card key={concept.id} concept={concept} labels={labels} testShare={testShare} />)}
      </ul>
      {never.length > 0 && (
        <p className="text-small">
          Never active on the test documents, so no metrics: concepts {never.map((c) => c.id).join(", ")}.
        </p>
      )}
    </div>
  );
}
