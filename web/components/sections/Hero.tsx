const TITLE =
  "From Feature Engineering to Feature Learning: An Interpretability Study of Deep NLP Models";
// Drafted by Claude and checked against results/ (metrics_summary.csv, rq4_overlap_sentiment.json);
// the author asked Claude to settle it. The second half was measured on unedited reviews.
const FINDING =
  "When people edited film reviews to flip their label, the engineered pipeline’s accuracy fell to the majority-class baseline and the fine-tuned model’s did not. On unedited reviews, the words chi-square selected from the training data only partly matched the words the fine-tuned model’s output was most sensitive to.";

const AUTHOR = "Arnab Mitra";
const SUPERVISOR = "Dr. Nikita Dalal";
const COURSE = "BS-MS, Department of Mathematics, HBTU";

export function Hero() {
  const button = "inline-flex min-h-12 items-center border border-ink px-6 font-semibold no-underline";
  return (
    <header id="top" className="flex flex-col items-center gap-6 py-16 text-center">
      <p className="text-subheading font-semibold tracking-widest">FeatureLens</p>
      <h1 className="text-title font-bold text-balance">{TITLE}</h1>
      <p className="text-small text-quiet">
        {AUTHOR}
        <br />
        Supervisor: {SUPERVISOR}
        <br />
        {COURSE}
      </p>
      <p className="w-full border-y border-rule py-6 text-subheading">{FINDING}</p>
      <div className="flex flex-wrap justify-center gap-3">
        <a href="#animation" className={`${button} bg-ink text-surface`}>Watch the explainer</a>
        <a href="#accuracy" className={button}>See the evidence</a>
      </div>
    </header>
  );
}
