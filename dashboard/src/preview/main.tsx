import { createRoot } from "react-dom/client";
import { Dashboard } from "../App";
import { readSettings, Studio } from "./Studio";
import { previewState } from "./scenarios";
import "../style.css";
import "./studio.css";

const root = createRoot(document.getElementById("root")!);
if (new URLSearchParams(location.search).get("canvas") === "1") {
  const { scenario, samples } = readSettings(location.search);
  const withGap = samples === "gap";
  const state = previewState(
    scenario,
    withGap ? 151 : Number(samples),
    withGap,
  );
  // Only this preview document uses fixture transport. In particular, trying the
  // Playground here must not submit a real inference request via Vite's proxy.
  window.fetch = async () =>
    Response.json(
      { error: { message: "Inference is disabled in the dashboard preview." } },
      { status: 503 },
    );
  root.render(<Dashboard state={state} initialEntries={["/"]} />);
} else {
  root.render(<Studio />);
}
