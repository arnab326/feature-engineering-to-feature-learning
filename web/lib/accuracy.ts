import { readData } from "./data";
import type { Accuracy, SentimentAccuracy, Version } from "./types";

export type AccuracyByVersion = Record<Version, Record<"engineered" | "learned", SentimentAccuracy>>;

/** Returns the two pipelines' accuracy rows by test version, or null if any is missing. */
export function sentimentAccuracy(): AccuracyByVersion | null {
  const rows = readData<Accuracy>("accuracy")?.sentiment.filter((row) => row.metric === "accuracy");
  const find = (model: string, version: Version) => rows?.find((row) => row.model === model && row.version === version);
  const pick = (version: Version) => ({ engineered: find("linear_bigram", version), learned: find("distilbert", version) });
  const found = { original: pick("original"), revised: pick("revised") };
  const complete = Object.values(found).every((pair) => pair.engineered && pair.learned);
  return complete ? (found as AccuracyByVersion) : null;
}
