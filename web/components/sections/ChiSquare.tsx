import { LinkedLists } from "@/components/charts/LinkedLists";
import { RankScatter } from "@/components/charts/RankScatter";
import { TopKBars } from "@/components/charts/TopKBars";
import { Section } from "@/components/Section";
import { StatCard } from "@/components/StatCard";
import { readData } from "@/lib/data";
import { agreementWord, overlapFinding } from "@/lib/findings";
import { NOT_MEASURED } from "@/lib/format";
import type { Rq4, Rq4Dataset, Rq4Method } from "@/lib/types";

type Source = "rq4Sentiment" | "rq4AgNews";

/** Returns the Spearman card and one top-k card per k for one attribution method. */
function Cards({ method, name, source }: { method: Rq4Method; name: string; source: Source }) {
  return (
    <div className="grid gap-4 sm:grid-cols-2">
      <StatCard
        label={`Spearman ρ, chi-square against ${name}`}
        value={method.spearman}
        format="correlation"
        beneath={{ kind: "baseline", label: "Chance baseline", value: null }}
        source={source}
      />
      {method.top_k.map((row) => (
        <StatCard
          key={row.k}
          label={`Top-${row.k} overlap, chi-square and ${name}`}
          value={row.overlap}
          format="percent"
          beneath={{ kind: "baseline", label: "Chance", value: row.chance }}
          source={source}
        />
      ))}
    </div>
  );
}

/** Returns one dataset's cards and charts for Integrated Gradients, then occlusion's cards. */
function Panel({ title, data, source }: { title: string; data: Rq4Dataset; source: Source }) {
  const { integrated_gradients: ig, occlusion } = data.methods;
  const listed = ig.top_k[Math.min(1, ig.top_k.length - 1)].k;
  return (
    <div className="flex flex-col gap-6">
      <h3 className="text-subheading font-semibold">{title}</h3>
      <Cards method={ig} name="Integrated Gradients" source={source} />
      <TopKBars rows={ig.top_k} finding={overlapFinding(ig.top_k)} source={source} />
      <LinkedLists words={ig.words} k={listed} source={source}
        finding={`Lines join the words that are in both top-${listed} lists; the others appear in one list only.`} />
      <RankScatter words={ig.words} source={source}
        finding={`Over the words compared, the chi-square and attribution rankings agree ${agreementWord(ig.spearman)}.`} />
      <h4 className="font-semibold">The same comparison with occlusion</h4>
      <p className="text-small">{overlapFinding(occlusion.top_k)}</p>
      <Cards method={occlusion} name="occlusion" source={source} />
    </div>
  );
}

export function ChiSquare() {
  const rq4 = readData<Rq4>("rq4");
  const sentiment = rq4?.datasets.sentiment;
  return (
    <Section
      id="chi-square"
      summary="Whether the words a statistical test picks from the training data are the words the deep model’s output is most sensitive to."
      measured={{
        formula: `Chi-square on binary term presence, training split only, top ${sentiment?.chi2.top_per_class ?? NOT_MEASURED} terms per class. A word’s attribution is its mean absolute score over the sampled test documents that hold it (at least ${sentiment?.min_documents ?? NOT_MEASURED}). ρ is the Spearman correlation of the two rankings over the shared words; top-k overlap = words in both top-k lists ÷ k; chance = k ÷ shared words. No significance test was run. “Weakly”, “moderately” and “strongly” follow cut points of our own, 0.3 and 0.6.`,
        source: "rq4Sentiment",
      }}
    >
      {rq4 ? (
        <>
          <Panel title="Film reviews (sentiment)" data={rq4.datasets.sentiment} source="rq4Sentiment" />
          <Panel title="AG News (four topics)" data={rq4.datasets.ag_news} source="rq4AgNews" />
        </>
      ) : (
        <p>{NOT_MEASURED}</p>
      )}
    </Section>
  );
}
