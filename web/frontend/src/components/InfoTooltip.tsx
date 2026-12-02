import React, { useState } from "react";
import { HelpCircle } from "lucide-react";

interface Props {
  text: string;
  label?: string;
}

export const InfoTooltip: React.FC<Props> = ({ text, label = "More info" }) => {
  const [open, setOpen] = useState(false);

  return (
    <span
      className="relative inline-flex items-center align-middle"
      onMouseEnter={() => setOpen(true)}
      onMouseLeave={() => setOpen(false)}
    >
      <button
        type="button"
        aria-label={label}
        onClick={() => setOpen((prev) => !prev)}
        onFocus={() => setOpen(true)}
        onBlur={() => setOpen(false)}
        className="ml-1 inline-flex items-center text-slate-400 transition hover:text-sky-600 focus:outline-none dark:text-slate-500 dark:hover:text-sky-400"
      >
        <HelpCircle className="h-3.5 w-3.5" />
      </button>
      {open && (
        <span
          role="tooltip"
          className="absolute bottom-full left-1/2 z-30 mb-1.5 w-60 max-w-[calc(100vw-2rem)] -translate-x-1/2 rounded-lg border border-slate-200 bg-slate-900 px-3 py-2 text-left text-xs font-normal leading-relaxed text-white shadow-lg dark:border-slate-700"
        >
          {text}
        </span>
      )}
    </span>
  );
};
