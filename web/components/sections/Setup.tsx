import { Section } from "@/components/Section";
import { readData } from "@/lib/data";
import { formatValue, NOT_MEASURED } from "@/lib/format";
import sources from "@/lib/sources.json";
import type { Meta } from "@/lib/types";

const DATASETS = { sentiment: "Film reviews (sentiment)", ag_news: "AG News (topic)" } as const;
const MODELS: Record<string, string> = {
  E2: "Engineered pipeline: TF-IDF (unigrams and bigrams), logistic regression",
  E3: "Deep model, fine-tuned",
  F3: "Deep model, fine-tuned",
};
const LOGS: Record<string, keyof typeof sources> = { E2: "trainLinearLog", E3: "trainLog", F3: "trainLogAgNews" };
const cell = "border-b border-rule px-1 py-2 text-left align-top break-words";

function SourceLink({ source }: { source: keyof typeof sources }) {
  return <a className="wrap-anywhere text-quiet" href={`/results/${sources[source]}`}>results/{sources[source]}</a>;
}

export function Setup() {
  const meta = readData<Meta>("meta");
  const counts = (dataset: keyof typeof DATASETS, split: string) =>
    formatValue(meta?.datasets[dataset].counts[split]?.original.total, "count");
  return (
    <Section id="setup" summary="Two datasets, two kinds of model, and where each model was trained.">
      <table className="w-full table-fixed text-small tabular-nums">
        <caption className="pb-2 text-left">
          Documents per split (dev is the validation split). The film reviews also have a human-revised version of each split.{" "}
          <SourceLink source="datasetSummary" />
        </caption>
        <thead>
          <tr>
            <th scope="col" className={`${cell} w-2/5`}>Dataset</th>
            {["train", "dev", "test"].map((name) => <th key={name} scope="col" className={cell}>{name}</th>)}
          </tr>
        </thead>
        <tbody>
          {(["sentiment", "ag_news"] as const).map((dataset) => (
            <tr key={dataset}>
              <th scope="row" className={`${cell} font-normal`}>{DATASETS[dataset]}</th>
              {["train", "dev", "test"].map((split) => <td key={split} className={cell}>{counts(dataset, split)}</td>)}
            </tr>
          ))}
        </tbody>
      </table>
      <table className="w-full table-fixed text-small">
        <caption className="pb-2 text-left">
          Trained models. The date is when the run log was last committed, not the time of the run.
        </caption>
        <thead>
          <tr>
            <th scope="col" className={`${cell} w-2/5`}>Model and data</th>
            {["Hardware", "Log"].map((name) => <th key={name} scope="col" className={cell}>{name}</th>)}
          </tr>
        </thead>
        <tbody>
          {meta?.runs.filter((run) => run.experiment in MODELS).map((run) => (
            <tr key={run.experiment}>
              <th scope="row" className={`${cell} font-normal`}>
                {MODELS[run.experiment]}
                {run.base_model && `: ${run.base_model}`}
                <span className="block text-quiet">{DATASETS[run.dataset]}</span>
              </th>
              <td className={cell}>{run.device ?? "not recorded in the log"}</td>
              <td className={cell}>
                {run.log_committed_at?.slice(0, 10) ?? NOT_MEASURED}
                <br />
                <SourceLink source={LOGS[run.experiment]} />
              </td>
            </tr>
          )) ?? <tr><td className={cell} colSpan={3}>{NOT_MEASURED}</td></tr>}
        </tbody>
      </table>
    </Section>
  );
}
