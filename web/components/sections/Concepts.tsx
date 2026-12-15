import { ChartFigure } from "@/components/charts/ChartFigure";
import { Section } from "@/components/Section";
import { StatCard } from "@/components/StatCard";
import { readData } from "@/lib/data";
import { formatValue, NOT_MEASURED, type Format } from "@/lib/format";
import { ConceptExplorer, type Concept } from "./ConceptExplorer";

type Sae = {
  name: string;
  main: boolean;
  settings: { model: string; m: number; lambda_cls: number | null };
  racc: { agreement_with_model: number; agreement_with_model_baseline_majority: number };
  summary: Record<string, number | null>;
  concepts: Concept[] | null;
};
type Concepts = { n_documents: number; top_words: number; encoder: string; saes: Sae[] };
type Meta = {
  labels: { ag_news: Record<string, string> };
  datasets: { ag_news: { counts: { test: { original: Record<string, number> } } } };
};

type Metric = { label: string; format: Format; value: (sae: Sae) => number | null; baseline: (sae: Sae) => number | null; baselineName: string };

const METRICS: Metric[] = [
  {
    label: "RAcc: agreement with the model’s own prediction",
    format: "percent",
    value: (s) => s.racc.agreement_with_model,
    baseline: (s) => s.racc.agreement_with_model_baseline_majority,
    baselineName: "majority class",
  },
  {
    label: "Conditional flip rate, mean over concepts",
    format: "percent",
    value: (s) => s.summary.flip_rate,
    baseline: (s) => s.summary.flip_rate_baseline_random_latent,
    baselineName: "random active latent",
  },
  {
    label: "ConceptSim, mean over concepts",
    format: "correlation",
    value: (s) => s.summary.concept_sim,
    baseline: (s) => s.summary.concept_sim_baseline_random_documents,
    baselineName: "random documents",
  },
  {
    label: "χ² overlap, mean over concepts",
    format: "percent",
    value: (s) => s.summary.chi2_overlap,
    baseline: (s) => s.summary.chi2_overlap_baseline_chance,
    baselineName: "chance",
  },
];

/** Returns a run's display name, its λ read from the data. */
function title(sae: Sae): string {
  return sae.settings.lambda_cls === null || sae.name === "topk"
    ? "Plain TopK"
    : `ClassifSAE (λ = ${sae.settings.lambda_cls})`;
}

/** Returns one metric as a dot plot: a row per autoencoder, the value a dot, its baseline a labelled tick. */
function DotPlot({ metric, saes }: { metric: Metric; saes: Sae[] }) {
  const all = saes.flatMap((s) => [metric.value(s), metric.baseline(s)]).filter((v): v is number => v !== null);
  const top = Math.max(...all) * 1.1 || 1;
  const x = (v: number) => 104 + (v / top) * 236;
  const above = saes.filter((s) => (metric.value(s) ?? -1) > (metric.baseline(s) ?? Infinity));
  const finding =
    above.length === saes.length ? `${metric.label}: both autoencoders are above their baseline (${metric.baselineName}).`
    : above.length === 0 ? `${metric.label}: neither autoencoder is above its baseline (${metric.baselineName}).`
    : `${metric.label}: only ${above.map(title).join(" and ")} is above its baseline (${metric.baselineName}).`;
  return (
    <div className="flex flex-col gap-1">
      <h4 className="text-small font-semibold">{metric.label}</h4>
      <ChartFigure width={360} height={24 + saes.length * 34} finding={finding} source="concepts">
        <line x1="104" x2="340" y1={10 + saes.length * 34} y2={10 + saes.length * 34} className="stroke-rule" />
        <text x="104" y={22 + saes.length * 34} fontSize="10" className="fill-quiet">0</text>
        {saes.map((sae, i) => {
          const row = 22 + i * 34;
          const value = metric.value(sae);
          const baseline = metric.baseline(sae);
          return (
            <g key={sae.name}>
              <text x="98" y={row + 4} textAnchor="end" fontSize="11">{title(sae)}</text>
              <line x1="104" x2="340" y1={row} y2={row} className="stroke-rule" strokeDasharray="1 3" />
              {baseline !== null && (
                <g className="fill-quiet">
                  <line x1={x(baseline)} x2={x(baseline)} y1={row - 9} y2={row + 9} strokeWidth="2" className="stroke-quiet" />
                  <text x={x(baseline)} y={row + 20} textAnchor="middle" fontSize="10">{metric.baselineName}</text>
                </g>
              )}
              {value !== null && <circle cx={x(value)} cy={row} r="5" />}
            </g>
          );
        })}
      </ChartFigure>
    </div>
  );
}

export function Concepts() {
  const data = readData<Concepts>("concepts");
  const meta = readData<Meta>("meta");
  const main = data?.saes.find((s) => s.main);
  const topk = data?.saes.find((s) => s.name === "topk");
  const compared = [main, topk].filter((s): s is Sae => Boolean(s));
  const sensitivity = data?.saes.filter((s) => !s.main && s.name !== "topk").map(title) ?? [];
  const counts = meta?.datasets.ag_news.counts.test.original;
  const labels = meta?.labels.ag_news ?? {};
  const classes = Object.values(labels);
  const testShare = Object.fromEntries(classes.map((c) => [c, counts && counts[c] / counts.total]));

  return (
    <Section
      id="concepts"
      summary="Whether a sparse autoencoder trained on the AG News model’s internal vectors yields concepts with readable words, and whether those words are the chi-square words."
      measured={{
        formula: `Sparse autoencoders on the [CLS] vectors of the AG News model, a simplified adaptation of Le Bail et al. (2026); every setting is ours, and M was lowered to ${formatValue(main?.settings.m, "count")} because of the dead-latent count. RAcc: share of test documents where the model’s classification layer, fed the reconstruction from the ${formatValue(main?.concepts?.length, "count")} concepts, agrees with the model. Conditional flip rate: share of a concept’s active documents whose prediction changes when that concept is removed, against removing a random active latent. ConceptSim: Le Bail et al.’s Eq. 5 with ${data?.encoder ?? NOT_MEASURED}, against random documents. χ² overlap: share of a concept’s ${formatValue(data?.top_words, "count")} enriched words among the chi-square words of its dominant class, against chance and against the other classes’ words. A concept is active wherever its activation is above zero. Measured on ${formatValue(data?.n_documents, "count")} AG News test documents.`,
        source: "concepts",
      }}
    >
      {!data || compared.length === 0 ? (
        <p>{NOT_MEASURED}</p>
      ) : (
        <>
          <h3 className="text-subheading font-semibold">ClassifSAE against plain TopK</h3>
          <p className="text-small">
            The two are not like for like: TopK’s concepts are its most active latents, while ClassifSAE’s are
            fixed in advance. Concepts never active are left out of the means. Most concepts are of one class,
            so the random-documents baseline of ConceptSim is weak.
          </p>
          {METRICS.map((metric) => <DotPlot key={metric.label} metric={metric} saes={compared} />)}
          <details className="text-small">
            <summary className="cursor-pointer py-2">The eight values</summary>
            <div className="grid gap-3 pt-2 sm:grid-cols-2">
              {compared.flatMap((sae) => METRICS.map((metric) => (
                <StatCard key={`${sae.name}-${metric.label}`} label={`${title(sae)}: ${metric.label}`}
                  value={metric.value(sae)} format={metric.format} source="concepts"
                  beneath={{ kind: "baseline", label: `Baseline, ${metric.baselineName}`, value: metric.baseline(sae) }} />
              )))}
            </div>
          </details>
          {sensitivity.length > 0 && (
            <p className="text-small text-quiet">
              Sensitivity runs ({sensitivity.join(", ")}) are in the source file and are not shown here.
            </p>
          )}

          <h3 className="text-subheading font-semibold">The concepts</h3>
          <p className="text-small">
            Each concept is named by the words most enriched in the documents where it is active. The names
            were written by Claude from those words and the activating documents shown, not by the author, and are
            labels rather than measurements. Filter by the class most of a concept’s documents are predicted as.
          </p>
          <ConceptExplorer
            runs={compared.filter((s) => s.concepts).map((s) => ({ name: s.name, title: title(s), concepts: s.concepts! }))}
            classes={classes}
            labels={labels}
            testShare={Object.fromEntries(Object.entries(testShare).filter((e): e is [string, number] => typeof e[1] === "number"))}
          />
        </>
      )}
    </Section>
  );
}
