import { Card, CardContent, CardHeader, CardTitle } from "./ui/card";
import type { Snapshot } from "../metrics";

/** Lifetime counters from a single snapshot, independent of the chart window. */
export function TokenUsageCard({ snapshot }: { snapshot?: Snapshot }) {
  const router = snapshot?.cascade_router;
  const cloud = (router?.models ?? []).reduce(
    (sum, model) => {
      if (!model.is_local) {
        sum.input += model.prompt_tokens;
        sum.output += model.completion_tokens;
      }
      return sum;
    },
    { input: 0, output: 0 },
  );
  const groups = [
    {
      label: "Input tokens",
      local: snapshot?.tokens.prompt,
      cloud: cloud.input,
    },
    {
      label: "Output tokens",
      local: snapshot?.tokens.generated,
      cloud: cloud.output,
    },
  ];
  return (
    <Card
      role="region"
      aria-labelledby="tokens-title"
      className="min-w-0 gap-4"
    >
      <CardHeader className="flex flex-row items-center justify-between gap-2">
        <CardTitle>
          <h2 id="tokens-title">Tokens</h2>
        </CardTitle>
        <span className="muted">Since startup</span>
      </CardHeader>
      <CardContent>
        <dl className="grid gap-6">
          {groups.map((g) => (
            <div key={g.label} className="min-w-0">
              <dt className="muted">{g.label}</dt>
              <dd className="numeric break-all text-4xl">
                {g.local === undefined
                  ? "—"
                  : (g.local + g.cloud).toLocaleString()}
              </dd>
              {router && g.local !== undefined && (
                <dd className="metric-caption">
                  Local {g.local.toLocaleString()} · Cloud{" "}
                  {g.cloud.toLocaleString()}
                </dd>
              )}
            </div>
          ))}
        </dl>
        <p className="footnote">
          Local input includes cached prompts; output counts committed tokens.
          {router &&
            " Local includes direct requests and router assessments. Cloud counts only usage reported by providers."}
        </p>
      </CardContent>
    </Card>
  );
}
