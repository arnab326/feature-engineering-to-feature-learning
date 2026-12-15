import { Section } from "@/components/Section";
import { readData } from "@/lib/data";
import { NOT_MEASURED } from "@/lib/format";

export function Audit() {
  const audit = readData<{ results: unknown }>("audit");
  return (
    <Section id="audit" summary="Whether the deep model or its concepts lean on shortcuts in social-media text, such as user names and links.">
      {!audit && (
        <p className="border border-rule p-4">
          <strong>{NOT_MEASURED}.</strong> This was an optional experiment and it was not run, so there is no
          result of either kind: nothing here says that shortcuts are present or absent.
        </p>
      )}
    </Section>
  );
}
