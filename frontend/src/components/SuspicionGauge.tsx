import React from "react";

interface SuspicionGaugeProps {
  score: number;
  lowThreshold?: number;
  highThreshold?: number;
}

export const SuspicionGauge: React.FC<SuspicionGaugeProps> = ({
  score,
  lowThreshold = 38,
  highThreshold = 62,
}) => {
  const clamped = Math.max(0, Math.min(100, score));
  const strokeColor =
    clamped >= highThreshold ? "#EF4444" : clamped <= lowThreshold ? "#10B981" : "#F59E0B";

  const radius = 58;
  const circumference = 2 * Math.PI * radius;
  const offset = circumference - (clamped / 100) * circumference;

  return (
    <div className="flex flex-col items-center">
      <div className="relative w-36 h-36 flex items-center justify-center">
        <svg className="w-full h-full -rotate-90" viewBox="0 0 140 140">
          <circle
            cx="70"
            cy="70"
            r={radius}
            fill="transparent"
            stroke="rgba(30, 41, 59, 0.9)"
            strokeWidth="12"
          />
          <circle
            cx="70"
            cy="70"
            r={radius}
            fill="transparent"
            stroke={strokeColor}
            strokeWidth="12"
            strokeDasharray={circumference}
            strokeDashoffset={offset}
            strokeLinecap="round"
            className="transition-all duration-700 ease-out"
          />
        </svg>
        <div className="absolute inset-0 flex flex-col items-center justify-center">
          <span className="text-3xl font-bold font-mono text-slate-100">
            {clamped.toFixed(1)}%
          </span>
          <span className="text-[11px] uppercase tracking-wider text-slate-400">
            Suspicion
          </span>
        </div>
      </div>
      <div className="mt-2 flex items-center gap-3 text-[11px] text-slate-400 font-mono">
        <span className="text-emerald-400">Real &le;{lowThreshold}%</span>
        <span>|</span>
        <span className="text-amber-400">Uncertain</span>
        <span>|</span>
        <span className="text-red-400">Fake &ge;{highThreshold}%</span>
      </div>
    </div>
  );
};

