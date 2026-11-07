import React from "react";
import { ShieldAlert, ShieldCheck, ShieldQuestion } from "lucide-react";

interface VerdictBadgeProps {
  label: string;
  size?: "sm" | "md" | "lg";
}

export const VerdictBadge: React.FC<VerdictBadgeProps> = ({ label, size = "md" }) => {
  const isFake = label === "FAKE" || label === "SYNTHETIC VOICE";
  const isReal = label === "REAL" || label === "REAL VOICE";

  const sizeClasses = {
    sm: "px-2.5 py-0.5 text-xs gap-1",
    md: "px-3 py-1 text-xs font-semibold gap-1.5",
    lg: "px-4 py-1.5 text-sm font-bold gap-2",
  }[size];

  if (isFake) {
    return (
      <span
        className={`inline-flex items-center rounded-full bg-red-500/15 text-red-400 border border-red-500/30 ${sizeClasses}`}
      >
        <ShieldAlert className={size === "lg" ? "w-4 h-4" : "w-3.5 h-3.5"} />
        {label}
      </span>
    );
  }

  if (isReal) {
    return (
      <span
        className={`inline-flex items-center rounded-full bg-emerald-500/15 text-emerald-400 border border-emerald-500/30 ${sizeClasses}`}
      >
        <ShieldCheck className={size === "lg" ? "w-4 h-4" : "w-3.5 h-3.5"} />
        {label}
      </span>
    );
  }

  return (
    <span
      className={`inline-flex items-center rounded-full bg-amber-500/15 text-amber-400 border border-amber-500/30 ${sizeClasses}`}
    >
      <ShieldQuestion className={size === "lg" ? "w-4 h-4" : "w-3.5 h-3.5"} />
      {label}
    </span>
  );
};

