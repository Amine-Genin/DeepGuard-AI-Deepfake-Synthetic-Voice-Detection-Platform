import React from "react";
import { NavLink, Outlet } from "react-router-dom";
import {
  Activity,
  BarChart3,
  Cpu,
  FileAudio,
  FileImage,
  FileVideo,
  History,
  LayoutDashboard,
  Settings,
  Shield,
  Terminal,
} from "lucide-react";

const navItems = [
  { to: "/", label: "Dashboard", icon: LayoutDashboard, end: true },
  { to: "/detect/image", label: "Image Detection", icon: FileImage },
  { to: "/detect/video", label: "Video Detection", icon: FileVideo },
  { to: "/detect/audio", label: "Audio Detection", icon: FileAudio },
  { to: "/history", label: "Analysis History", icon: History },
  { to: "/evaluation", label: "Model Evaluation", icon: BarChart3 },
  { to: "/models-status", label: "Model Status", icon: Cpu },
  { to: "/settings", label: "Settings", icon: Settings },
];

export const DashboardLayout: React.FC = () => {
  return (
    <div className="min-h-screen flex flex-col lg:flex-row bg-navy-950 text-slate-100">
      {/* Sidebar */}
      <aside className="w-full lg:w-72 border-b lg:border-b-0 lg:border-r border-slate-800/80 bg-navy-900/90 backdrop-blur-xl flex flex-col justify-between shrink-0">
        <div>
          {/* Brand Header */}
          <div className="p-6 border-b border-slate-800/80 flex items-center gap-3.5">
            <div className="w-10 h-10 rounded-xl bg-gradient-to-br from-cyan-500 to-violet-600 flex items-center justify-center shadow-lg shadow-cyan-500/20">
              <Shield className="w-6 h-6 text-white" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h1 className="text-lg font-bold tracking-tight text-white">DeepGuard AI</h1>
                <span className="text-[10px] font-mono uppercase px-1.5 py-0.5 rounded bg-cyan-500/15 text-cyan-300 border border-cyan-500/30">
                  v1.0
                </span>
              </div>
              <p className="text-xs text-slate-400">Anti-Fraud Media Forensics</p>
            </div>
          </div>

          {/* Navigation */}
          <nav className="p-4 space-y-1">
            {navItems.map((item) => {
              const Icon = item.icon;
              return (
                <NavLink
                  key={item.to}
                  to={item.to}
                  end={item.end}
                  className={({ isActive }) =>
                    `flex items-center gap-3 px-3.5 py-2.5 rounded-lg text-sm font-medium transition-all ${
                      isActive
                        ? "bg-gradient-to-r from-cyan-500/20 to-violet-500/10 text-cyan-300 border border-cyan-500/30 shadow-sm"
                        : "text-slate-400 hover:text-slate-200 hover:bg-slate-800/50"
                    }`
                  }
                >
                  <Icon className="w-4 h-4" />
                  {item.label}
                </NavLink>
              );
            })}
          </nav>
        </div>

        {/* Academic Attribution Footer */}
        <div className="p-4 m-4 rounded-xl bg-slate-900/90 border border-slate-800/90 space-y-2">
          <div className="flex items-center justify-between text-xs text-cyan-400 font-mono">
            <span className="flex items-center gap-1.5">
              <Terminal className="w-3.5 h-3.5" /> M2I — CEH Group 9
            </span>
            <span className="flex items-center gap-1 text-emerald-400">
              <Activity className="w-3 h-3" /> Ready
            </span>
          </div>
          <div className="text-xs text-slate-300 font-medium">
            Amine Genin &amp; Aymane Bensaadoun
          </div>
          <p className="text-[11px] text-slate-400 leading-relaxed">
            AI detection is probabilistic and provides forensic decision support rather than absolute proof.
          </p>
        </div>
      </aside>

      {/* Main Content */}
      <main className="flex-1 min-w-0 overflow-y-auto">
        <div className="max-w-7xl mx-auto p-6 lg:p-8">
          <Outlet />
        </div>
      </main>
    </div>
  );
};
