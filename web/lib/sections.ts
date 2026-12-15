/** The fourteen sections in page order. The nav and every section heading read from here. */
export const SECTIONS = [
  { id: "top", title: "FeatureLens" },
  { id: "animation", title: "The explainer" },
  { id: "questions", title: "The questions" },
  { id: "setup", title: "Setup" },
  { id: "accuracy", title: "Accuracy" },
  { id: "robustness", title: "Robustness to human edits" },
  { id: "chi-square", title: "Chi-square versus deep attributions" },
  { id: "layers", title: "Inside the layers" },
  { id: "concepts", title: "Inside the concepts" },
  { id: "audit", title: "Shortcut audit" },
  { id: "explanations", title: "What explanations do and do not show" },
  { id: "limitations", title: "Limitations" },
  { id: "reproduce", title: "Reproduce it" },
  { id: "references", title: "References" },
] as const;

export type SectionId = (typeof SECTIONS)[number]["id"];
