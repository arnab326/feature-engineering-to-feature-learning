import { Section } from "@/components/Section";
import { StatCard } from "@/components/StatCard";
import { readData } from "@/lib/data";
import { NOT_MEASURED } from "@/lib/format";
import { LayersChart, type ProbeRow } from "./LayersChart";

type Probing = { setup: { probe: string; hidden_states: string }; rows: ProbeRow[] };

const NAMES = { pretrained: "pretrained model", finetuned: "fine-tuned model" };

export function Layers() {
  const probing = readData<Probing>("probing");
  const rows = probing?.rows ?? [];
  const last = Math.max(...rows.map((row) => row.layer));
  return (
    <Section
      id="layers"
      summary="At each of the deep model’s hidden states (the embedding output and each transformer layer), how well a simple linear probe can read off three properties of a review."
      measured={{
        formula: `One linear probe per hidden state, property and model: ${probing?.setup.probe ?? NOT_MEASURED}. Hidden states: ${probing?.setup.hidden_states ?? NOT_MEASURED}. Length and depth are split into thirds at the probe-training quantiles (ours). Majority baseline: the commonest probe-training class scored on the probe-test reviews. Control task: the same probe trained on a seeded shuffle of the labels. Selectivity = accuracy − control accuracy. A probe shows that a property is linearly decodable, not that the model uses it.`,
        source: "probing",
      }}
    >
      {rows.length === 0 ? (
        <p>{NOT_MEASURED}</p>
      ) : (
        <>
          <LayersChart rows={rows} />
          <p className="text-small">
            The reviews probed are the training reviews the fine-tuned model was trained on, so its sentiment probe
            is not measured on unseen text.
          </p>
          <div className="grid gap-4 sm:grid-cols-2">
            {(["pretrained", "finetuned"] as const).map((variant) => {
              const row = rows.find((r) => r.variant === variant && r.layer === last && r.property === "sentiment");
              return (
                <StatCard
                  key={variant}
                  label={`Sentiment probe at the last hidden state (layer ${last}), ${NAMES[variant]}`}
                  value={row?.accuracy}
                  format="percent"
                  lens="learned"
                  source="probing"
                  beneath={[
                    { kind: "baseline", label: "Majority-class baseline", value: row?.majority },
                    { kind: "baseline", label: "Control task (shuffled labels)", value: row?.control_accuracy },
                  ]}
                />
              );
            })}
          </div>
        </>
      )}
    </Section>
  );
}
