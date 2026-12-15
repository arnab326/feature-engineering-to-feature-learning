"use client";

import { useEffect, useRef, useState } from "react";
import { SECTIONS } from "@/lib/sections";

/** Returns the sticky list of sections, marking the one being read. */
export function SectionNav() {
  const [current, setCurrent] = useState<string>(SECTIONS[0].id);
  const menu = useRef<HTMLDetailsElement>(null);

  useEffect(() => {
    // The current section is the last one whose top has reached the top of the window (6rem of slack).
    function update() {
      const atEnd = window.innerHeight + window.scrollY >= document.body.scrollHeight - 2;
      const passed = SECTIONS.filter((section) => {
        const element = document.getElementById(section.id);
        return element && element.getBoundingClientRect().top <= 96;
      });
      const found = atEnd ? SECTIONS[SECTIONS.length - 1] : passed[passed.length - 1];
      setCurrent((found ?? SECTIONS[0]).id);
    }
    update();
    window.addEventListener("scroll", update, { passive: true });
    window.addEventListener("resize", update);
    return () => {
      window.removeEventListener("scroll", update);
      window.removeEventListener("resize", update);
    };
  }, []);

  const list = (
    <ol className="flex flex-col text-small">
      {SECTIONS.map((section, index) => {
        const here = section.id === current;
        return (
          <li key={section.id}>
            <a
              href={`#${section.id}`}
              aria-current={here ? "location" : undefined}
              onClick={() => menu.current?.removeAttribute("open")}
              className={`flex gap-2 py-1 no-underline ${here ? "font-semibold text-ink underline" : "text-quiet"}`}
            >
              <span aria-hidden="true" className={here ? "" : "invisible"}>▸</span>
              {index + 1}. {section.title}
            </a>
          </li>
        );
      })}
    </ol>
  );

  const title = SECTIONS.find((section) => section.id === current)!.title;
  return (
    <nav aria-label="Sections" className="sticky top-0 z-10 bg-surface lg:max-h-screen lg:self-start lg:overflow-y-auto lg:py-12">
      <details ref={menu} className="border-b border-rule lg:hidden">
        <summary className="cursor-pointer px-4 py-3 text-small">Section: {title}</summary>
        <div className="max-h-[70vh] overflow-y-auto px-4 pb-3">{list}</div>
      </details>
      <div className="hidden lg:block">{list}</div>
    </nav>
  );
}
