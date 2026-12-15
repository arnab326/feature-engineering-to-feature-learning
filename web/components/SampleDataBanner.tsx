import { readData } from "@/lib/data";

/** Returns a warning while the exported data is absent; nothing once it has loaded at build time. */
export function SampleDataBanner() {
  if (readData("meta")) return null;
  return (
    <p role="status" className="border-b-4 border-ink p-4 font-semibold">
      The measured data has not loaded. Every value on this page reads “not measured”.
    </p>
  );
}
