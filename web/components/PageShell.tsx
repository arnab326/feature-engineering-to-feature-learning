import type { ReactNode } from "react";
import { SampleDataBanner } from "./SampleDataBanner";
import { SectionNav } from "./SectionNav";

/** Returns the page frame: banner, section nav and the reading column. */
export function PageShell({ children }: { children: ReactNode }) {
  return (
    <>
      <SampleDataBanner />
      <div className="mx-auto max-w-6xl lg:grid lg:grid-cols-[16rem_minmax(0,1fr)] lg:gap-8 lg:px-4">
        <SectionNav />
        <main className="min-w-0 max-w-3xl px-4">{children}</main>
      </div>
    </>
  );
}
