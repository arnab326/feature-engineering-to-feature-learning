import { Section } from "@/components/Section";
import { readData } from "@/lib/data";
import { formatValue, NOT_MEASURED } from "@/lib/format";

const STEPS = [
  { what: "Set up (Python 3.11)", command: "python -m venv .venv\npip install -r requirements.txt\npytest -q" },
  { what: "Data", command: "python -m src.data --download\npython -m src.data --check" },
  { what: "The two pipelines", command: "python -m src.train_linear\npython -m src.train_transformer\npython -m src.evaluate --all" },
  { what: "Explanations and their checks", command: "python -m src.data --select\npython -m src.explain_linear --e6\npython -m src.explain_transformer --e6\npython -m src.occlusion --e6\npython -m src.overlap\npython -m src.faithfulness" },
  { what: "Chi-square, layers and concepts", command: "python -m src.select --dataset sentiment\npython -m src.rq4_overlap --dataset sentiment\npython -m src.probe --variants pretrained finetuned\npython -m src.sae --model topk\npython -m src.sae --model classifsae\npython -m src.concepts" },
  { what: "This site", command: "python -m src.export_demo\ncd web\nnpm install\nnpm run build" },
];

export function Reproduce() {
  const meta = readData<{ seed: number; git_commit: string }>("meta");
  return (
    <Section id="reproduce" summary="The commands, in order. The README lists every step, including the other seeds and the news dataset.">
      <p className="text-small wrap-anywhere">
        Project seed: {formatValue(meta?.seed, "count")}. This site’s numbers were exported from commit{" "}
        {meta?.git_commit ?? NOT_MEASURED}. The repository is private.
      </p>
      <ol className="flex flex-col gap-4">
        {STEPS.map(({ what, command }) => (
          <li key={what}>
            <p className="font-semibold">{what}</p>
            <pre className="mt-1 border border-rule p-3 font-mono text-small whitespace-pre-wrap wrap-anywhere">{command}</pre>
          </li>
        ))}
      </ol>
    </Section>
  );
}
