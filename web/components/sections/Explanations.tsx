import { Section } from "@/components/Section";
import { StatCard } from "@/components/StatCard";
import { readData } from "@/lib/data";
import { NOT_MEASURED } from "@/lib/format";

type Overlap = { model: string; method: string; k: number; overlap: number; chance: number; n_documents: number };
type Faith = { model: string; method: string; k_label: string; comprehensiveness: number; sufficiency: number };
type Explained = { edit_overlap: Overlap[]; faithfulness: Faith[] };

const LENS = { linear_bigram: "engineered", distilbert: "learned" } as const;
const MODEL: Record<string, string> = { linear_bigram: "Engineered pipeline", distilbert: "Deep model" };
const METHOD: Record<string, string> = {
  contribution: "exact contributions",
  integrated_gradients: "Integrated Gradients",
  occlusion: "occlusion",
};

const who = (row: { model: string; method: string }) => `${MODEL[row.model]}, ${METHOD[row.method]}`;
const lens = (model: string) => LENS[model as keyof typeof LENS];

/** Returns comprehensiveness and sufficiency cards, each beside removing random words. */
function FaithCards({ rows, all }: { rows: Faith[]; all: Faith[] }) {
  return (
    <div className="grid gap-4 sm:grid-cols-2">
      {rows.flatMap((row) => {
        const random = all.find((r) => r.method === "random" && r.model === row.model && r.k_label === row.k_label);
        return (["comprehensiveness", "sufficiency"] as const).map((metric) => (
          <StatCard
            key={`${row.model}-${row.method}-${row.k_label}-${metric}`}
            label={`${metric === "comprehensiveness" ? "Comprehensiveness (higher is better)" : "Sufficiency (lower is better)"}, k = ${row.k_label}: ${who(row)}`}
            value={row[metric]}
            format="correlation"
            lens={lens(row.model)}
            source="faithfulness"
            beneath={{ kind: "baseline", label: "Random words", value: random?.[metric] }}
          />
        ));
      })}
    </div>
  );
}

export function Explanations() {
  const data = readData<Explained>("explanations");
  const overlap = data?.edit_overlap ?? [];
  const faith = data?.faithfulness ?? [];
  const ranked = faith.filter((row) => row.method !== "random");
  const random = (row: Faith) => faith.find((r) => r.method === "random" && r.model === row.model && r.k_label === row.k_label);
  const aboveChance = overlap.every((row) => row.overlap > row.chance);
  const beatsRandom = ranked.every((row) => {
    const base = random(row);
    return base !== undefined && row.comprehensiveness > base.comprehensiveness && row.sufficiency < base.sufficiency;
  });
  const headline = "10";
  const documents = overlap[0]?.n_documents ?? NOT_MEASURED;

  return (
    <Section
      id="explanations"
      summary="Two separate checks on the word scores: whether they point where a person edited, and whether the model’s output depends on the words they pick."
      measured={{
        formula: `Means over ${documents} fixed test reviews, original version. Edit-Overlap@k = top-k words that the human replaced or deleted ÷ the smaller of k and the number of such words; chance = the expected value for k words drawn at random. Comprehensiveness = drop in the predicted class’s probability when the top-k words are removed. Sufficiency = drop when only the top-k words are kept. The last two follow DeYoung et al. (2020); the idea of testing against human edits is from Kaushik et al. (2021).`,
        source: "faithfulness",
      }}
    >
      {!data ? (
        <p>{NOT_MEASURED}</p>
      ) : (
        <>
          <h3 className="text-subheading font-semibold">Plausibility: do the scores point at the human edits?</h3>
          <p>
            {aboveChance
              ? "Every model and method picked edited words more often than chance would, and none came close to picking only edited words."
              : "Not every model and method picked edited words more often than chance would."}
          </p>
          <div className="grid gap-4 sm:grid-cols-2">
            {overlap.map((row) => (
              <StatCard
                key={`${row.model}-${row.method}-${row.k}`}
                label={`Edit-Overlap@${row.k}: ${who(row)}`}
                value={row.overlap}
                format="percent"
                lens={lens(row.model)}
                source="overlap"
                beneath={{ kind: "baseline", label: "Chance", value: row.chance }}
              />
            ))}
          </div>

          <h3 className="text-subheading font-semibold">Faithfulness: does the output depend on those words?</h3>
          <p>
            {beatsRandom
              ? "At every k, and for every model and method, the highest-scored words changed the output more when removed, and preserved it better when kept alone, than random words did."
              : "The highest-scored words did not beat random words at every k for every model and method."}
          </p>
          <FaithCards rows={ranked.filter((row) => row.k_label === headline)} all={faith} />
          <details className="text-small">
            <summary className="cursor-pointer py-2">The other values of k</summary>
            <div className="pt-2">
              <FaithCards rows={ranked.filter((row) => row.k_label !== headline)} all={faith} />
            </div>
          </details>

          <h3 className="text-subheading font-semibold">What these scores do not show</h3>
          <ul className="flex list-disc flex-col gap-2 pl-6">
            <li>A word score measures how sensitive the output was to that word. It is not a model’s reasoning.</li>
            <li>A plausible explanation need not be faithful: the two checks above ask different questions.</li>
            <li>Removing words makes text no one would write, so part of a change may come from the damaged text.</li>
            <li>The engineered and deep scores come from different procedures, so their sizes are not comparable.</li>
          </ul>
        </>
      )}
    </Section>
  );
}
