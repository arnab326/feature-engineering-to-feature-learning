import type { ReactNode } from "react";
import { SECTIONS, type SectionId } from "@/lib/sections";
import sources from "@/lib/sources.json";

type Props = {
  id: SectionId;
  summary?: string;
  measured?: { formula: string; source: keyof typeof sources };
  children?: ReactNode;
};

/** Returns one section: heading, one plain sentence, content, and how it was measured. */
export function Section({ id, summary, measured, children }: Props) {
  const title = SECTIONS.find((section) => section.id === id)!.title;
  return (
    <section id={id} aria-labelledby={`${id}-title`} className="scroll-mt-16 border-t border-rule py-12">
      <h2 id={`${id}-title`} className="text-heading font-semibold">{title}</h2>
      {summary && <p className="mt-2 text-quiet">{summary}</p>}
      <div className="mt-6 flex flex-col gap-6">{children}</div>
      {measured && (
        <details className="mt-6 text-small">
          <summary className="cursor-pointer py-2">How this was measured</summary>
          <p>{measured.formula}</p>
          <a className="wrap-anywhere text-quiet" href={`/results/${sources[measured.source]}`}>
            Source: results/{sources[measured.source]}
          </a>
        </details>
      )}
    </section>
  );
}
