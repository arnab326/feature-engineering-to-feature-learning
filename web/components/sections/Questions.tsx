import { Section } from "@/components/Section";

const QUESTIONS = [
  { id: "RQ1", question: "How accurate is each pipeline on held-out film reviews?", href: "#accuracy" },
  { id: "RQ2", question: "How does each behave on reviews edited by people so the correct label flips?", href: "#robustness" },
  { id: "RQ3", question: "Do each model’s attributions point at the words those people edited?", href: "#explanations" },
  { id: "RQ4", question: "Do chi-square words and transformer attributions point at the same signals?", href: "#chi-square" },
];

export function Questions() {
  return (
    <Section id="questions" summary="Four questions, each answered in its own section.">
      <ul className="grid gap-4 sm:grid-cols-2">
        {QUESTIONS.map(({ id, question, href }) => (
          <li key={id} className="border border-rule">
            <a href={href} className="flex h-full flex-col gap-2 p-4 no-underline">
              <span className="text-small text-quiet">{id}</span>
              <span>{question}</span>
              <span className="text-small underline">Go to the answer</span>
            </a>
          </li>
        ))}
      </ul>
    </Section>
  );
}
