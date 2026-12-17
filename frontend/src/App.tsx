import { useEffect, useState } from "react";

type HealthState =
  | { status: "checking" }
  | { status: "connected"; payload: string }
  | { status: "offline"; error: string };

const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL ?? "http://localhost:8000";

export function App() {
  const [health, setHealth] = useState<HealthState>({ status: "checking" });

  useEffect(() => {
    const controller = new AbortController();

    async function checkBackend() {
      try {
        const response = await fetch(`${API_BASE_URL}/health`, {
          signal: controller.signal,
        });
        if (!response.ok) {
          throw new Error(`HTTP ${response.status}`);
        }
        const data: { status?: string } = await response.json();
        setHealth({
          status: "connected",
          payload: data.status ?? "ok",
        });
      } catch (err) {
        if (controller.signal.aborted) return;
        setHealth({
          status: "offline",
          error: err instanceof Error ? err.message : "Unable to reach API",
        });
      }
    }

    void checkBackend();
    return () => controller.abort();
  }, []);

  return (
    <main className="min-h-screen bg-slate-950 text-slate-100 flex items-center justify-center p-6">
      <div className="max-w-xl w-full rounded-2xl border border-slate-800 bg-slate-900/70 p-8 shadow-xl">
        <span className="inline-flex items-center rounded-full bg-indigo-500/10 px-3 py-1 text-xs font-medium text-indigo-300 ring-1 ring-inset ring-indigo-500/30">
          FastAPI + React + TypeScript + Tailwind CSS
        </span>

        <h1 className="mt-4 text-3xl font-bold tracking-tight text-white">
          andaaz-se
        </h1>
        <p className="mt-2 text-sm text-slate-300">
          Full-stack web application skeleton is ready for development.
        </p>

        <div className="mt-6 rounded-xl border border-slate-800 bg-slate-950/60 p-4">
          <div className="flex items-center justify-between text-sm">
            <span className="text-slate-400">Backend API ({API_BASE_URL})</span>
            {health.status === "checking" && (
              <span className="text-amber-300 font-medium">Checking...</span>
            )}
            {health.status === "connected" && (
              <span className="text-emerald-400 font-medium">
                Connected ({health.payload})
              </span>
            )}
            {health.status === "offline" && (
              <span className="text-rose-400 font-medium">
                Offline ({health.error})
              </span>
            )}
          </div>
        </div>
      </div>
    </main>
  );
}

export default App;
