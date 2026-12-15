import { Section } from "@/components/Section";

const LIMITS = [
  ["A reproduction with a small extension.", "Nothing here is a new method. The autoencoder is a simplified adaptation of Le Bail et al. (2026), not a reproduction of it."],
  ["Few explained documents.", "The edit and faithfulness checks use a small fixed set of reviews, so their means are uncertain."],
  ["No significance test for the word comparison.", "The overlaps are reported beside chance, and the rank correlation has no measured chance baseline."],
  ["Long reviews are cut.", "The deep model reads a fixed number of tokens; words past that point have no score."],
  ["Occlusion saturates on news text.", "A likely reason for its near-chance overlap there, not tested, is that the model is so confident that deleting one word hardly moves its probability."],
  ["Probes show decodability only.", "A property a probe can read is not thereby used by the model, and the fine-tuned model had seen the probed reviews."],
  ["Autoencoder settings are ours.", "The number of latents was lowered after too many stayed unused, and TopK’s shown concepts are chosen differently from ClassifSAE’s."],
  ["Concepts are mostly of one class.", "That makes the random-documents baseline of ConceptSim weak. Their names were written by Claude and are not measurements."],
  ["One seed for the news model.", "Its best epoch was also the last one allowed."],
  ["No shortcut audit.", "The optional experiment was not run."],
  ["Two datasets, one backbone, English only.", "Nothing here says how the findings carry over elsewhere."],
];

export function Limitations() {
  return (
    <Section id="limitations" summary="What limits how far these results can be taken.">
      <ul className="flex flex-col gap-3">
        {LIMITS.map(([lead, rest]) => (
          <li key={lead}><strong>{lead}</strong> {rest}</li>
        ))}
      </ul>
    </Section>
  );
}
