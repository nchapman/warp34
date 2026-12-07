import { useState } from "react";
import { scenarioIds, type ScenarioId } from "./scenarios";

const scenarios: Record<ScenarioId, string> = {
  connecting: "Connecting · no snapshots",
  idle: "Idle · zero traffic",
  steady: "Steady generation",
  busy: "Busy · queue, cache and speculation",
  router: "Router · local and cloud traffic",
  stale: "Disconnected · last known data",
};
const histories = {
  "1": "First sample",
  "16": "30 seconds",
  "151": "5 minutes",
  gap: "5 minutes · missing 30 seconds",
};
const widths = {
  fluid: "Fill window",
  "390": "Phone · 390px",
  "820": "Tablet · 820px",
  "1440": "Desktop · 1440px",
};

function choice<T extends string>(
  value: string | null,
  options: readonly T[],
  fallback: T,
): T {
  return options.find((option) => option === value) ?? fallback;
}
export function readSettings(search: string) {
  const params = new URLSearchParams(search);
  return {
    scenario: choice(params.get("scenario"), scenarioIds, "steady"),
    samples: choice(params.get("samples"), Object.keys(histories), "151"),
    width: choice(params.get("width"), Object.keys(widths), "fluid"),
  };
}

export function Studio() {
  const [settings, setSettings] = useState(() =>
    readSettings(window.location.search),
  );
  function select(key: keyof typeof settings, value: string) {
    const url = new URL(window.location.href);
    url.searchParams.set(key, value);
    window.history.replaceState(null, "", url);
    setSettings(readSettings(url.search));
  }
  const canvas = `?canvas=1&scenario=${settings.scenario}&samples=${settings.samples}`;
  return (
    <div className="preview-studio">
      <header className="preview-toolbar">
        <div>
          <h1>Dashboard preview</h1>
          <p>Synthetic data · no engine connection</p>
        </div>
        <label>
          Scenario
          <select
            value={settings.scenario}
            onChange={(e) => select("scenario", e.target.value)}
          >
            {scenarioIds.map((id) => (
              <option key={id} value={id}>
                {scenarios[id]}
              </option>
            ))}
          </select>
        </label>
        <label>
          History
          <select
            value={settings.samples}
            disabled={settings.scenario === "connecting"}
            onChange={(e) => select("samples", e.target.value)}
          >
            {Object.entries(histories).map(([key, label]) => (
              <option key={key} value={key}>
                {label}
              </option>
            ))}
          </select>
        </label>
        <label>
          Viewport
          <select
            value={settings.width}
            onChange={(e) => select("width", e.target.value)}
          >
            {Object.entries(widths).map(([key, label]) => (
              <option key={key} value={key}>
                {label}
              </option>
            ))}
          </select>
        </label>
      </header>
      <div className="preview-stage">
        <iframe
          title="Dashboard with synthetic metrics"
          src={canvas}
          style={{
            width: settings.width === "fluid" ? "100%" : `${settings.width}px`,
          }}
        />
      </div>
    </div>
  );
}
