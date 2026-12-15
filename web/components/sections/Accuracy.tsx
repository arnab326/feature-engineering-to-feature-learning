import { AccuracyBars } from "@/components/charts/AccuracyBars";
import { Section } from "@/components/Section";
import { StatCard } from "@/components/StatCard";
import { sentimentAccuracy } from "@/lib/accuracy";
import { readData } from "@/lib/data";
import { NOT_MEASURED } from "@/lib/format";
import type { Accuracy as AccuracyData } from "@/lib/types";

const NAMES = { engineered: "Engineered pipeline", learned: "Deep model" };

export function Accuracy() {
  const rows = sentimentAccuracy();
  const news = readData<AccuracyData>("accuracy")?.ag_news.find((row) => row.metric === "accuracy");
  const ahead = rows && (["original", "revised"] as const).every((v) => rows[v].learned.mean > rows[v].engineered.mean);
  return (
    <Section
      id="accuracy"
      summary="How often each pipeline gets a held-out review right, on the original and the revised test set."
      measured={{
        formula:
          "Accuracy = correct predictions ÷ documents. Bars are the mean over seeds; error bars are one sample standard deviation across seeds. Each interval is for a single seed: accuracy ± 1.96 × √(accuracy × (1 − accuracy) ÷ documents). The baseline always predicts the commonest training class.",
        source: "metrics",
      }}
    >
      {!rows && <p>{NOT_MEASURED}</p>}
      {rows && (
        <>
          <AccuracyBars rows={rows} finding={ahead
            ? "The deep model is more accurate than the engineered pipeline on both test sets."
            : "The deep model is not more accurate than the engineered pipeline on every test set."} />
          <div className="grid gap-4 sm:grid-cols-2">
            {(["original", "revised"] as const).flatMap((version) =>
              (["engineered", "learned"] as const).map((lens) => {
                const row = rows[version][lens];
                const interval = row.seed_intervals[0];
                return (
                  <StatCard
                    key={`${version}-${lens}`}
                    label={`${NAMES[lens]}, ${version} test set, mean of ${row.n_seeds} seeds`}
                    value={row.mean}
                    format="percent"
                    lens={lens}
                    source="metricsSummary"
                    beneath={[
                      { kind: "interval", label: `95% interval, seed ${interval?.seed ?? ""}`, low: interval?.ci95_low, high: interval?.ci95_high },
                      { kind: "baseline", label: "Standard deviation across seeds", value: row.std_sample },
                      { kind: "baseline", label: "Majority-class baseline", value: row.baseline_majority_class },
                    ]}
                  />
                );
              }),
            )}
          </div>
          <p className="text-small">
            The interval and the error bar answer different questions: the interval is the uncertainty from the
            number of test reviews, for one trained model; the error bar is how much retraining with another seed
            moves the score. The engineered pipeline’s solver has no random step, so its seeds give the same model.
          </p>
        </>
      )}
      <StatCard
        label="Deep model on the AG News test subset (four topics, one seed)"
        value={news?.value}
        format="percent"
        lens="learned"
        source="agNewsMetrics"
        beneath={[
          { kind: "interval", label: "95% interval", low: news?.ci95_low, high: news?.ci95_high },
          { kind: "baseline", label: "Majority-class baseline", value: news?.baseline_majority_class },
        ]}
      />
    </Section>
  );
}
