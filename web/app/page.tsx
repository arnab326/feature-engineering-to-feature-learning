import { PageShell } from "@/components/PageShell";
import { Accuracy } from "@/components/sections/Accuracy";
import { AnimationSection } from "@/components/sections/AnimationSection";
import { Audit } from "@/components/sections/Audit";
import { ChiSquare } from "@/components/sections/ChiSquare";
import { Concepts } from "@/components/sections/Concepts";
import { Explanations } from "@/components/sections/Explanations";
import { Hero } from "@/components/sections/Hero";
import { Layers } from "@/components/sections/Layers";
import { Limitations } from "@/components/sections/Limitations";
import { Questions } from "@/components/sections/Questions";
import { References } from "@/components/sections/References";
import { Reproduce } from "@/components/sections/Reproduce";
import { Robustness } from "@/components/sections/Robustness";
import { Setup } from "@/components/sections/Setup";

export default function Page() {
  return (
    <PageShell>
      <Hero />
      <AnimationSection />
      <Questions />
      <Setup />
      <Accuracy />
      <Robustness />
      <ChiSquare />
      <Layers />
      <Concepts />
      <Audit />
      <Explanations />
      <Limitations />
      <Reproduce />
      <References />
    </PageShell>
  );
}
