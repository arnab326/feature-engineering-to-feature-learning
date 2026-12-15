import { SlopeChart } from "@/components/charts/SlopeChart";
import { Section } from "@/components/Section";
import { sentimentAccuracy, type AccuracyByVersion } from "@/lib/accuracy";
import { NOT_MEASURED } from "@/lib/format";

/** Returns how one pipeline's accuracy moved, in words. */
function movement(rows: AccuracyByVersion, lens: "engineered" | "learned"): string {
  const { mean, baseline_majority_class: baseline } = rows.revised[lens];
  if (mean - baseline < 0.001) return "falls to the majority-class baseline";
  return mean < rows.original[lens].mean ? "falls" : "rises";
}

export function Robustness() {
  const rows = sentimentAccuracy();
  return (
    <Section
      id="robustness"
      summary="What happens when people edit each test review just enough to flip its correct label."
      measured={{
        formula:
          "The same accuracy, measured on the original test reviews and on their human-revised counterparts (mean over seeds). Nothing is trained or chosen on the revised set. The idea of counterfactual edits is from Kaushik et al. (2021).",
        source: "metricsSummary",
      }}
    >
      {rows ? (
        <SlopeChart rows={rows}
          finding={`From the original to the revised reviews, the engineered pipeline’s accuracy ${movement(rows, "engineered")}, and the deep model’s ${movement(rows, "learned")}.`} />
      ) : (
        <p>{NOT_MEASURED}</p>
      )}
      <p className="text-small">The values, intervals and baselines are on the cards in the accuracy section.</p>
    </Section>
  );
}
