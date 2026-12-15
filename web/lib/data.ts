import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";

/** Returns one exported data file, read at build time, or null if it is absent or not measured. */
export function readData<T>(name: string): T | null {
  const path = join(process.cwd(), "public", "data", `${name}.json`);
  if (!existsSync(path)) return null;
  const data = JSON.parse(readFileSync(path, "utf-8"));
  return data.status === "measured" ? (data as T) : null;
}
