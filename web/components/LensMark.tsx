export type Lens = "engineered" | "learned";

/** Returns the hue plus a shape and a word, so the meaning survives without colour. */
export function LensMark({ lens }: { lens: Lens }) {
  const engineered = lens === "engineered";
  return (
    <span className={`inline-flex items-center gap-1 text-small ${engineered ? "text-engineered" : "text-learned"}`}>
      <svg aria-hidden="true" viewBox="0 0 10 10" width="10" height="10" fill="currentColor">
        {engineered ? <rect width="10" height="10" /> : <circle cx="5" cy="5" r="5" />}
      </svg>
      {engineered ? "Engineered features" : "Learned representations"}
    </span>
  );
}
