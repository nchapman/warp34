import { useEffect, useRef, useState } from "react";
import {
  Check,
  Copy,
  Clock,
  Layers,
  LayoutDashboard,
  Plug,
  SquareTerminal,
} from "lucide-react";
import { Button } from "./components/ui/button";
import { Badge } from "./components/ui/badge";
import {
  Card,
  CardHeader,
  CardTitle,
  CardContent,
  CardDescription,
} from "./components/ui/card";
import { Alert, AlertTitle, AlertDescription } from "./components/ui/alert";
import { Tabs, TabsList, TabsTrigger, TabsContent } from "./components/ui/tabs";
import {
  BrowserRouter,
  Link,
  MemoryRouter,
  NavLink,
  Navigate,
  Route,
  Routes,
  useLocation,
} from "react-router";
import { apiUrl, baseOriginUrl, detectBasePath } from "./basePath";
import { Chart, type Point } from "./LazyChart";
import { TokenUsageCard } from "./components/TokenUsageCard";
import { Playground } from "./Playground";
import { isImageModel as isQwenImageModel } from "./playground";
import {
  compactTokens,
  counterRate,
  duration,
  histogramDelta,
  percent,
  percentile,
  quantile,
  ratio,
  recentHistogram,
  uptime,
  usd,
  type CascadeRouterMetrics,
  type Pool,
  type Snapshot,
} from "./metrics";
import { useMetrics, type MetricsState } from "./useMetrics";
import warp34Logo from "./assets/warp34-logo.png";

const number = (value: number | null | undefined) =>
  value === undefined || value === null
    ? "—"
    : value.toLocaleString(undefined, { maximumFractionDigits: 0 });

const formatContextTokens = (tokens: number): string =>
  tokens >= 1024 && tokens % 1024 === 0
    ? `${tokens / 1024}k`
    : tokens >= 1000
      ? `${(tokens / 1000).toFixed(tokens >= 10_000 ? 0 : 1)}k`
      : `${tokens}`;

function CascadeRouterCard({
  router,
  localModel,
}: {
  router: CascadeRouterMetrics;
  localModel: string;
}) {
  const total = router.total_requests;
  const localShare = ratio(router.local_requests, total);
  const avgCloudCost =
    router.cloud_requests > 0
      ? router.total_spend_usd / router.cloud_requests
      : null;

  const rows = router.models.map((m) => {
    return {
      ...m,
      displayName: m.is_local ? localModel : m.model,
      share: ratio(m.requests, total),
      color: m.is_local ? "var(--aqua)" : "var(--brand)",
    };
  });

  return (
    <Card
      role="region"
      className="router-card min-w-0 gap-4"
      aria-labelledby="router-title"
    >
      <CardHeader className="flex flex-row items-center justify-between gap-2">
        <CardTitle>
          <h2 id="router-title">Router (experimental)</h2>
        </CardTitle>
        <span className="muted numeric">
          {total > 0
            ? `${router.mean_router_latency_ms.toFixed(1)} ms avg · ${number(total)} routed`
            : "Idle · 0 routed"}
        </span>
      </CardHeader>
      <CardContent>
        <div className="router-summary">
          <div className="router-kpi">
            <span className="router-kpi-label">Local share</span>
            <strong className="numeric">{percent(localShare)}</strong>
            <span className="router-kpi-sub">
              {number(router.local_requests)} local ·{" "}
              {number(router.cloud_requests)} cloud
            </span>
          </div>
          <div className="router-kpi">
            <span className="router-kpi-label">Cloud spend</span>
            <strong className="numeric">{usd(router.total_spend_usd)}</strong>
            <span className="router-kpi-sub">
              {avgCloudCost !== null
                ? `${(avgCloudCost * 100).toFixed(2)}¢ / cloud req`
                : "No cloud turns"}
            </span>
          </div>
          <div className="router-kpi">
            <span className="router-kpi-label">Cloud escalation</span>
            <strong className="numeric">
              {number(
                router.intake_cloud_requests + router.reassess_cloud_requests,
              )}
            </strong>
            <span className="router-kpi-sub">
              {number(router.intake_cloud_requests)} intake ·{" "}
              {number(router.reassess_cloud_requests)} reassess
            </span>
          </div>
          <div className="router-kpi">
            <span className="router-kpi-label">Fallbacks to local</span>
            <strong className="numeric">
              {number(router.router_fallbacks)}
            </strong>
            <span className="router-kpi-sub">
              {number(router.cloud_upstream_errors)} upstream errors
            </span>
          </div>
        </div>

        <div
          className="router-split-track"
          role="img"
          aria-label={
            total > 0
              ? rows
                  .map((r) => `${r.displayName} ${percent(r.share)}`)
                  .join(", ")
              : "No routed requests yet"
          }
        >
          {rows.map((r) =>
            r.requests > 0 ? (
              <span
                key={r.model}
                className="router-split-seg"
                style={{
                  width: `${(r.requests / Math.max(1, total)) * 100}%`,
                  background: r.color,
                }}
                title={`${r.displayName}: ${r.requests} (${percent(r.share)})`}
              />
            ) : null,
          )}
        </div>

        {rows.length > 0 ? (
          <table className="router-table">
            <thead>
              <tr>
                <th>Model</th>
                <th className="align-right">Requests</th>
                <th className="align-right">Share</th>
                <th className="align-right">In / Out tokens</th>
                <th className="align-right">Spend</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.model}>
                  <td>
                    <span className="router-model-cell">
                      <i
                        className="router-dot"
                        style={{ background: r.color }}
                      />
                      <span className="router-model-name" title={r.displayName}>
                        {r.displayName}
                      </span>
                      <span
                        className={`router-badge${r.is_local ? " router-badge-local" : ""}`}
                      >
                        {r.is_local ? "local" : "cloud"}
                      </span>
                    </span>
                  </td>
                  <td className="align-right" data-label="Requests">
                    {number(r.requests)}
                  </td>
                  <td className="align-right" data-label="Share">
                    {percent(r.share)}
                  </td>
                  <td className="align-right" data-label="In / Out tokens">
                    {r.is_local && !router.local_usage_tracked
                      ? "—"
                      : `${compactTokens(r.prompt_tokens)} / ${compactTokens(r.completion_tokens)}`}
                  </td>
                  <td className="align-right" data-label="Spend">
                    {r.is_local ? "$0.00" : usd(r.spend_usd)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        ) : (
          <p className="metric-caption">
            Waiting for routed traffic on <code>{localModel}-router</code>.
          </p>
        )}

        <p className="footnote">
          The router chooses local or cloud, not a thinking level. Cloud spend
          is estimated from reported usage and models.dev pricing. This table
          covers routed requests only; see Tokens for engine-wide usage.
        </p>
      </CardContent>
    </Card>
  );
}

function PoolBar({
  name,
  pool,
  unit,
}: {
  name: string;
  pool: Pool | undefined;
  unit: string;
}) {
  const available =
    pool && pool.capacity > 0 && pool.active !== null && pool.free !== null;
  const active = available ? (100 * (pool.active ?? 0)) / pool.capacity : 0;
  const cached = available ? (100 * pool.cached) / pool.capacity : 0;
  return (
    <div className="pool">
      <div className="pool-heading">
        <span>{name}</span>
        <span className="numeric">
          {available ? `${active.toFixed(1)}% active` : "Unavailable"}
        </span>
      </div>
      <div
        className="pool-track"
        role="img"
        aria-label={
          available
            ? `${name}: ${pool.active} active, ${pool.cached} evictable, ${pool.free} free of ${pool.capacity} ${unit}`
            : `${name} capacity unavailable`
        }
      >
        <span className="pool-active" style={{ width: `${active}%` }} />
        <span className="pool-cached" style={{ width: `${cached}%` }} />
      </div>
      <div className="pool-detail">
        <span>
          {available
            ? `${number(pool.cached)} cached · ${number(pool.free)} free`
            : `${number(pool?.free)} free`}
        </span>
        <span>
          {number(pool?.capacity)} {unit}
        </span>
      </div>
    </div>
  );
}

function throughputPoints(history: Snapshot[], decisionMode = false): Point[] {
  return history.map((s, i) => ({
    time: s.uptime_seconds,
    requests: s.requests.running + s.requests.waiting,
    value: counterRate(history.slice(Math.max(0, i - 5), i + 1), (sample) =>
      decisionMode ? sample.tokens.computed : sample.tokens.generated,
    ),
  }));
}
function latencyPoints(history: Snapshot[], key: "ttft" | "e2e"): Point[] {
  return history.map((s) => {
    const first = history.find(
      (sample) => sample.uptime_seconds >= s.uptime_seconds - 30,
    )!;
    const p95 = quantile(
      histogramDelta(first.latency[key], s.latency[key]),
      0.95,
    );
    return { time: s.uptime_seconds, value: p95 ? p95.value * 1000 : null };
  });
}

function Status({ state }: { state: MetricsState }) {
  const snapshot = state.history.at(-1);
  let label = "Connecting";
  let style = "muted";
  if (state.connection === "offline") {
    label = "Disconnected";
    style = "danger";
  } else if (state.connection === "paused") label = "Paused";
  else if (state.connection === "live") {
    label =
      snapshot?.status === "ready"
        ? "Engine ready"
        : snapshot?.status === "stopping"
          ? "Stopping"
          : "Engine unhealthy";
    style = snapshot?.status === "ready" ? "healthy" : "danger";
  }
  return (
    <Badge
      variant="outline"
      className={
        style === "healthy"
          ? "text-[var(--aqua)]"
          : style === "danger"
            ? "text-red-400"
            : "text-muted-foreground"
      }
      role="status"
    >
      <span aria-hidden="true" className="size-1.5 rounded-full bg-current" />
      {label}
    </Badge>
  );
}

function Overview({ state }: { state: MetricsState }) {
  const { history, connection } = state;
  const latest = history.at(-1);
  const first = history[0];
  const fresh = connection === "live";
  const ttftRaw = recentHistogram(history, "ttft");
  const e2eRaw = recentHistogram(history, "e2e");
  const isDecisionWorkload = Boolean(
    latest &&
    first &&
    history.length > 1 &&
    latest.tokens.generated === first.tokens.generated &&
    (latest.tokens.computed > first.tokens.computed ||
      (e2eRaw && e2eRaw.count > 0 && (!ttftRaw || ttftRaw.count === 0))),
  );
  const genRate = fresh
    ? counterRate(history, (s) => s.tokens.generated)
    : null;
  const promptRate = fresh
    ? counterRate(history, (s) => s.tokens.computed)
    : null;
  const rate = isDecisionWorkload ? promptRate : genRate;
  const throughputTitle = isDecisionWorkload
    ? "Prompt evaluation throughput"
    : "Generation throughput";
  const latencyKey = !ttftRaw?.count && e2eRaw?.count ? "e2e" : "ttft";
  const latency = latencyKey === "ttft" ? ttftRaw : e2eRaw;
  const latencyTitle =
    latencyKey === "ttft" ? "Time to first token" : "End-to-end latency";
  const queue = recentHistogram(history, "queue");
  const pacing = recentHistogram(history, "time_per_output_token");
  const cached =
    latest && first && history.length > 1
      ? ratio(
          latest.tokens.cached - first.tokens.cached,
          latest.tokens.cached -
            first.tokens.cached +
            latest.tokens.computed -
            first.tokens.computed,
        )
      : null;
  const speculation = latest?.speculation;
  const specEnabled =
    latest &&
    !["none", "off", "disabled"].includes(
      latest.config.speculation.toLowerCase(),
    );
  const loraAdapters = latest?.config.lora_adapters ?? [];
  return (
    <>
      <h1 className="sr-only">Overview</h1>
      {connection === "offline" && (
        <Alert variant="destructive" className="mb-5">
          <AlertTitle>Connection lost.</AlertTitle>
          <AlertDescription>
            {state.error}.{" "}
            {latest
              ? "Showing the last received snapshot; "
              : "No metrics received yet; "}
            retrying automatically.
          </AlertDescription>
        </Alert>
      )}
      {latest && latest.status !== "ready" && (
        <Alert variant="destructive" className="mb-5">
          <AlertTitle>
            {latest.status === "stopping"
              ? "The engine is shutting down."
              : "The inference worker is unhealthy."}{" "}
          </AlertTitle>
          <AlertDescription>
            Metrics remain available for diagnosis.
          </AlertDescription>
        </Alert>
      )}
      <section className="engine-strip" aria-label="Engine configuration">
        <div className="model-icon" aria-hidden="true">
          <Layers className="size-6" />
        </div>
        <div className="model-info">
          <span className="eyebrow">LOADED MODEL</span>
          <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
            <span className="model-name" title={latest?.model}>
              {latest?.model ?? "Waiting for engine…"}
            </span>
            <div className="flex min-w-0 flex-wrap gap-2">
              <Badge variant="secondary">
                TP {latest?.config.tp_size ?? "—"}
              </Badge>
              {latest?.config.dp_size && latest.config.dp_size > 1 ? (
                <Badge
                  variant="secondary"
                  title="Data-parallel replicas; engine counters are aggregated"
                >
                  DP {latest.config.dp_size}
                </Badge>
              ) : null}
              <Badge variant="secondary">
                {latest?.config.kv_format.toUpperCase() ?? "—"} KV
              </Badge>
              {latest?.config.max_model_len ? (
                <Badge variant="secondary">
                  {formatContextTokens(latest.config.max_model_len)} ctx
                </Badge>
              ) : null}
              {specEnabled && (
                <Badge variant="secondary">{latest.config.speculation}</Badge>
              )}
              {loraAdapters.length > 0 && (
                <Badge
                  variant="outline"
                  title={`Loaded LoRA adapters: ${loraAdapters.join(", ")}`}
                >
                  {loraAdapters.length === 1
                    ? `LoRA: ${loraAdapters[0]}`
                    : `${loraAdapters.length} LoRAs`}
                </Badge>
              )}
            </div>
          </div>
          {loraAdapters.length > 1 && (
            <span
              className="model-adapters"
              title={`Loaded LoRA adapters: ${loraAdapters.join(", ")}`}
            >
              LoRA: {loraAdapters.join(", ")}
            </span>
          )}
        </div>
        <span className="window-label ml-auto">
          <Clock className="size-4" aria-hidden="true" />
          Up to 5 min history
        </span>
      </section>
      <div className="primary-grid">
        <Card
          role="region"
          className="min-w-0 gap-4"
          aria-labelledby="throughput-title"
        >
          <CardHeader className="flex flex-row items-center justify-between gap-2">
            <CardTitle>
              <h2 id="throughput-title">{throughputTitle}</h2>
            </CardTitle>
          </CardHeader>
          <CardContent>
            <div className="flex flex-wrap items-baseline justify-between gap-x-3">
              <div className="hero-number numeric">
                {rate === null ? "—" : number(rate)}
                <span>tok/s</span>
              </div>
              <p className="metric-caption">
                {isDecisionWorkload
                  ? "Aggregate prompt evaluation · trailing 10 seconds"
                  : "Aggregate engine output · trailing 10 seconds"}
              </p>
            </div>
            <div className="my-2 flex flex-wrap items-center gap-x-5 gap-y-1 text-xs">
              <span className="legend">
                <i className="w-5 border-t-2 border-[var(--chart-1)]" />
                {isDecisionWorkload ? "Prompt" : "Output"} tok/s · left
              </span>
              <span className="legend">
                <i className="w-5 border-t-2 border-dashed border-[var(--chart-2)]" />
                Requests · right
              </span>
              <span className="muted">
                {number(latest?.requests.running)} running ·{" "}
                {number(latest?.requests.waiting)} queued
              </span>
            </div>
            <Chart
              showRequests
              points={throughputPoints(history, isDecisionWorkload)}
              label={throughputTitle}
              unit="tokens per second"
            />
          </CardContent>
        </Card>
        <div className="grid min-w-0 content-start gap-3">
          <TokenUsageCard snapshot={latest} />
          <section
            className="rounded-xl border bg-card px-5 py-3"
            aria-label="Engine request outcomes"
          >
            <div className="flex justify-between gap-2">
              <h2>Request outcomes</h2>
              <span className="muted">Since startup</span>
            </div>
            <div className="request-totals">
              <div>
                <span>Completed</span>
                <strong>{number(latest?.requests.completed)}</strong>
              </div>
              <div>
                <span>Cancelled</span>
                <strong>{number(latest?.requests.cancelled)}</strong>
              </div>
              <div>
                <span>Failed</span>
                <strong className={latest?.requests.failed ? "error-text" : ""}>
                  {number(latest?.requests.failed)}
                </strong>
              </div>
            </div>
          </section>
        </div>
      </div>
      <div className="secondary-grid">
        <Card
          role="region"
          className="min-w-0 gap-4"
          aria-labelledby="latency-title"
        >
          <CardHeader className="flex flex-row items-center justify-between gap-2">
            <CardTitle>
              <h2 id="latency-title">{latencyTitle}</h2>
            </CardTitle>
            <span className="muted">Engine</span>
          </CardHeader>
          <CardContent>
            <div className="latency-values">
              <div>
                <strong className="numeric">
                  {percentile(quantile(latency, 0.5))}
                </strong>
                <span>p50</span>
              </div>
              <div>
                <strong className="numeric">
                  {percentile(quantile(latency, 0.95))}
                </strong>
                <span>p95</span>
              </div>
            </div>
            <Chart
              points={latencyPoints(history, latencyKey)}
              label={`Estimated p95 engine ${latencyTitle.toLowerCase()}, trailing 30 seconds`}
              unit="milliseconds"
              compact
            />
            <div className="detail-row">
              <span>Queue p95</span>
              <span>{percentile(quantile(queue, 0.95))}</span>
            </div>
            <div className="detail-row">
              <span>
                {pacing && pacing.count > 0
                  ? "Time / output token"
                  : isDecisionWorkload
                    ? "Mean decision E2E"
                    : "Time / output token"}
              </span>
              <span>
                {duration(
                  pacing && pacing.count > 0
                    ? pacing.sum / pacing.count
                    : isDecisionWorkload && e2eRaw && e2eRaw.count > 0
                      ? e2eRaw.sum / e2eRaw.count
                      : null,
                )}
              </span>
            </div>
            <p className="footnote">
              Percentiles cover the observed window; the chart uses trailing
              30-second estimates. Both exclude HTTP preprocessing.
              <br />
              Token pacing is a completed-request average, not SSE timing.
            </p>
          </CardContent>
        </Card>
        <Card
          role="region"
          className="min-w-0 gap-4"
          aria-labelledby="cache-title"
        >
          <CardHeader className="flex flex-row items-center justify-between gap-2">
            <CardTitle>
              <h2 id="cache-title">Prefix reuse</h2>
            </CardTitle>
            <span className="muted">Observed window</span>
          </CardHeader>
          <CardContent>
            <div className="secondary-number numeric">{percent(cached)}</div>
            <p className="metric-caption">
              Cached ÷ (cached + computed) prompt tokens in the observed window
            </p>
            <div
              className="cache-track"
              role="img"
              aria-label={
                cached === null
                  ? "No prompt observations in this window"
                  : `${percent(cached)} cached out of cached plus computed prompt tokens in the observed window`
              }
            >
              <span style={{ width: `${(cached ?? 0) * 100}%` }} />
            </div>
            <div className="detail-row">
              <span>Cached tokens since startup</span>
              <span>{number(latest?.tokens.cached)}</span>
            </div>
            <div className="detail-row">
              <span>Computed prompt tokens since startup</span>
              <span>{number(latest?.tokens.computed)}</span>
            </div>
            {specEnabled && speculation && (
              <div className="speculation">
                <span className="eyebrow">SPECULATIVE DECODING</span>
                <div className="detail-row">
                  <span>
                    {speculation.draft_tokens === null
                      ? "Verify rounds"
                      : "Draft acceptance"}
                  </span>
                  <span>
                    {speculation.draft_tokens === null
                      ? number(speculation.rounds)
                      : percent(
                          ratio(
                            speculation.accepted_tokens,
                            speculation.draft_tokens,
                          ),
                        )}
                  </span>
                </div>
                <div className="detail-row">
                  <span>Tokens / verify round</span>
                  <span>
                    {speculation.rounds
                      ? (
                          1 +
                          speculation.accepted_tokens / speculation.rounds
                        ).toFixed(2)
                      : "—"}
                  </span>
                </div>
              </div>
            )}
            <p className="footnote">
              The lifetime cache metric uses submitted prompt tokens as its
              denominator. Speculation totals are since startup.
              <br />
              Draft proposals are not counted as output.
            </p>
          </CardContent>
        </Card>
        <Card
          role="region"
          className="min-w-0 gap-4"
          aria-labelledby="capacity-title"
        >
          <CardHeader className="flex flex-row items-center justify-between gap-2">
            <CardTitle>
              <h2 id="capacity-title">Cache capacity</h2>
            </CardTitle>
            <span className="muted">Target pools</span>
          </CardHeader>
          <CardContent>
            <PoolBar name="KV cache" pool={latest?.pools.kv} unit="pages" />
            <PoolBar name="GDN state" pool={latest?.pools.gdn} unit="slots" />
            {latest?.pools.gdn_checkpoints && (
              <div className="detail-row">
                <span>WHT128-Q8 checkpoints</span>
                <span className="numeric">
                  L1 {number(latest.pools.gdn_checkpoints.vram_used)}/
                  {number(latest.pools.gdn_checkpoints.vram_capacity)} VRAM · L2{" "}
                  {number(latest.pools.gdn_checkpoints.host_used)}/
                  {number(latest.pools.gdn_checkpoints.host_capacity)} RAM
                </span>
              </div>
            )}
            <div className="capacity-legend">
              <span>
                <i className="violet-dot" />
                Active / reserved
              </span>
              <span>
                <i className="indigo-dot" />
                Evictable
              </span>
              <span>
                <i className="free-dot" />
                Free
              </span>
            </div>
            <p className="footnote">
              Cached resources can be reclaimed for new requests. High cache
              occupancy alone is not pressure.
            </p>
          </CardContent>
        </Card>
      </div>
      {latest?.cascade_router && (
        <CascadeRouterCard
          router={latest.cascade_router}
          localModel={latest.model}
        />
      )}
    </>
  );
}

type AgentTabId = "claude-code" | "codex" | "opencode" | "pi" | "aider" | "sdk";

interface AgentSnippet {
  label: string;
  code: string;
}

interface AgentGuideSpec {
  id: AgentTabId;
  title: string;
  protocol: string;
  summary: string;
  snippets: AgentSnippet[];
}

function sanitizeModelForSnippet(model: string | null): string {
  const trimmed = model?.trim() ?? "";
  if (trimmed.length > 0 && /^[A-Za-z0-9._/:+-]+$/.test(trimmed)) {
    return trimmed;
  }
  return "nchapman/Qwen3.5-4B-W4A16-HGPTQ";
}

function CopyCodeBlock({ label, code }: { label: string; code: string }) {
  const [copied, setCopied] = useState(false);
  const [copyError, setCopyError] = useState(false);
  const timerRef = useRef<number | null>(null);
  useEffect(() => {
    return () => {
      if (timerRef.current !== null) {
        window.clearTimeout(timerRef.current);
      }
    };
  }, []);
  const onCopy = () => {
    setCopyError(false);
    if (!navigator.clipboard?.writeText) {
      setCopyError(true);
      return;
    }
    navigator.clipboard
      .writeText(code)
      .then(() => {
        setCopied(true);
        if (timerRef.current !== null) {
          window.clearTimeout(timerRef.current);
        }
        timerRef.current = window.setTimeout(() => {
          timerRef.current = null;
          setCopied(false);
        }, 1600);
      })
      .catch(() => {
        setCopied(false);
        setCopyError(true);
      });
  };
  return (
    <div className="connect-snippet">
      <div className="connect-snippet-header">
        <span className="connect-snippet-label">{label}</span>
        <Button
          type="button"
          variant="ghost"
          size="sm"
          aria-label={`${copied ? "Copied" : "Copy"} ${label}`}
          onClick={onCopy}
        >
          {copied ? <Check aria-hidden="true" /> : <Copy aria-hidden="true" />}
          <span aria-live="polite">{copied ? "Copied" : "Copy"}</span>
        </Button>
      </div>
      {copyError && (
        <Alert variant="destructive">
          <AlertTitle>Could not copy.</AlertTitle>
          <AlertDescription>
            Select and copy the snippet manually.
          </AlertDescription>
        </Alert>
      )}
      <pre
        tabIndex={0}
        aria-label={label}
        className="overflow-x-auto rounded-md border bg-background p-4 text-[13px] leading-relaxed text-foreground"
      >
        {code}
      </pre>
    </div>
  );
}

function ConnectionGuide({
  model,
  kvPages,
  maxModelLen,
}: {
  model: string | null;
  kvPages: number | null;
  maxModelLen: number | null;
}) {
  const basePath = detectBasePath();
  const base = baseOriginUrl(window.location.origin, basePath);
  const activeModel = sanitizeModelForSnippet(model);
  const ctxTokens =
    maxModelLen && maxModelLen > 0
      ? maxModelLen
      : kvPages && kvPages > 0
        ? kvPages * 16
        : 32768;
  const maxOutTokens = Math.min(
    32768,
    Math.max(512, Math.floor(ctxTokens / 4)),
  );
  const compactLimit = Math.floor(ctxTokens * 0.75);

  const guides: AgentGuideSpec[] = [
    {
      id: "claude-code",
      title: "Claude Code",
      protocol: "Anthropic Messages API · /v1/messages",
      summary:
        "Claude Code appends /v1/messages to ANTHROPIC_BASE_URL automatically — pass the server root without /v1. Set CLAUDE_CODE_MAX_OUTPUT_TOKENS to size each turn's output budget within the active context window; warp34 natively serves /v1/messages/count_tokens and strips cch= billing headers so MambaRadixCache prefixes stay warm.",
      snippets: [
        {
          label: "Quick launch (terminal)",
          code: `ANTHROPIC_BASE_URL=${base} \\\nANTHROPIC_AUTH_TOKEN=warp34 \\\nCLAUDE_CODE_MAX_OUTPUT_TOKENS=${maxOutTokens} \\\nANTHROPIC_DEFAULT_SONNET_MODEL="${activeModel}" \\\nANTHROPIC_DEFAULT_OPUS_MODEL="${activeModel}" \\\nANTHROPIC_DEFAULT_HAIKU_MODEL="${activeModel}" \\\nclaude --model "${activeModel}"`,
        },
        {
          label: "Persistent config (~/.claude/settings.json)",
          code: `{\n  "env": {\n    "ANTHROPIC_BASE_URL": "${base}",\n    "ANTHROPIC_AUTH_TOKEN": "warp34",\n    "CLAUDE_CODE_MAX_OUTPUT_TOKENS": "${maxOutTokens}",\n    "ANTHROPIC_DEFAULT_SONNET_MODEL": "${activeModel}",\n    "ANTHROPIC_DEFAULT_OPUS_MODEL": "${activeModel}",\n    "ANTHROPIC_DEFAULT_HAIKU_MODEL": "${activeModel}"\n  }\n}`,
        },
      ],
    },
    {
      id: "codex",
      title: "Codex CLI",
      protocol: "OpenAI Responses API · /v1/responses",
      summary:
        'OpenAI Codex CLI requires wire_api = "responses" (POST /v1/responses), which warp34 implements natively with both stateful previous_response_id chaining and stateless histories.',
      snippets: [
        {
          label: "Provider profile (~/.codex/config.toml)",
          code: `model = "${activeModel}"\nmodel_provider = "warp34"\nmodel_context_window = ${ctxTokens}\nmodel_auto_compact_token_limit = ${compactLimit}\n\n[model_providers.warp34]\nname = "warp34"\nbase_url = "${base}/v1"\nenv_key = "WARP34_API_KEY"\nwire_api = "responses"`,
        },
        {
          label: "Run Codex CLI",
          code: `export WARP34_API_KEY=warp34\ncodex -m "${activeModel}"`,
        },
      ],
    },
    {
      id: "opencode",
      title: "OpenCode",
      protocol: "OpenAI-Compatible · /v1/chat/completions",
      summary:
        "Configure warp34 in opencode.json using @ai-sdk/openai-compatible and declare limit.context so OpenCode tracks context usage and auto-compacts before hitting the KV pool ceiling.",
      snippets: [
        {
          label: "~/.config/opencode/opencode.json (or project opencode.json)",
          code: `{\n  "$schema": "https://opencode.ai/config.json",\n  "provider": {\n    "warp34": {\n      "npm": "@ai-sdk/openai-compatible",\n      "name": "warp34",\n      "options": {\n        "baseURL": "${base}/v1",\n        "apiKey": "warp34"\n      },\n      "models": {\n        "${activeModel}": {\n          "name": "${activeModel}",\n          "limit": {\n            "context": ${ctxTokens},\n            "output": ${maxOutTokens}\n          }\n        }\n      }\n    }\n  },\n  "model": "warp34/${activeModel}"\n}`,
        },
      ],
    },
    {
      id: "pi",
      title: "Pi Agent",
      protocol: "OpenAI Completions / Responses · ~/.pi/agent/models.json",
      summary:
        "Add warp34 to ~/.pi/agent/models.json, then run /model inside Pi to select the model (reload happens automatically when opening /model).",
      snippets: [
        {
          label: "~/.pi/agent/models.json",
          code: `{\n  "$schema": "https://pi.dev/schemas/models.schema.json",\n  "providers": {\n    "warp34": {\n      "baseUrl": "${base}/v1",\n      "api": "openai-completions",\n      "apiKey": "warp34",\n      "models": [\n        {\n          "id": "${activeModel}",\n          "contextWindow": ${ctxTokens},\n          "maxTokens": ${maxOutTokens}\n        }\n      ]\n    }\n  }\n}`,
        },
      ],
    },
    {
      id: "aider",
      title: "Aider / Continue / Cline",
      protocol: "OpenAI Chat Completions · /v1/chat/completions",
      summary:
        "Any tool that accepts an OpenAI-compatible base URL (/v1) can connect directly. For Cline or Roo Code, choose 'OpenAI Compatible', set Base URL to the /v1 address, and set the context window to match your server.",
      snippets: [
        {
          label: "Aider CLI",
          code: `OPENAI_API_BASE=${base}/v1 \\\nOPENAI_API_KEY=warp34 \\\naider --model "openai/${activeModel}"`,
        },
        {
          label: "Continue (~/.continue/config.yaml)",
          code: `models:\n  - name: "${activeModel}"\n    provider: openai\n    model: "${activeModel}"\n    apiBase: "${base}/v1"\n    apiKey: "warp34"`,
        },
      ],
    },
    {
      id: "sdk",
      title: "Python & cURL",
      protocol: "OpenAI SDK (/v1) & Anthropic SDK (root URL)",
      summary:
        "The OpenAI SDK expects /v1 in base_url, whereas the Anthropic SDK appends /v1/messages itself and expects the root origin.",
      snippets: [
        {
          label: "Python — OpenAI & Anthropic SDKs",
          code: `from openai import OpenAI\nfrom anthropic import Anthropic\n\n# OpenAI Chat Completions or Responses API (/v1 suffix)\noai = OpenAI(base_url="${base}/v1", api_key="warp34")\nresp = oai.chat.completions.create(\n    model="${activeModel}",\n    messages=[{"role": "user", "content": "Hello from warp34!"}],\n)\n\n# Anthropic Messages API (no /v1 suffix)\nanth = Anthropic(base_url="${base}", api_key="warp34")\nmsg = anth.messages.create(\n    model="${activeModel}",\n    max_tokens=1024,\n    messages=[{"role": "user", "content": "Hello from warp34!"}],\n)`,
        },
        {
          label: "cURL — OpenAI Chat Completions",
          code: `curl ${base}/v1/chat/completions \\\n  -H "Content-Type: application/json" \\\n  -d '{\n    "model": "${activeModel}",\n    "messages": [{"role": "user", "content": "Hello!"}],\n    "max_tokens": 256\n  }'`,
        },
      ],
    },
  ];

  return (
    <>
      <div className="section-heading">
        <div>
          <h1>Connect</h1>
          <p>One engine. Your tools.</p>
        </div>
      </div>

      <Card
        role="region"
        aria-labelledby="connect-title"
        className="mb-5 min-w-0"
      >
        <CardHeader>
          <span className="eyebrow">CODING AGENTS &amp; SDKS</span>
          <CardTitle>
            <h2 id="connect-title" className="text-xl font-semibold">
              Bring your coding agent.
            </h2>
          </CardTitle>
          <CardDescription className="max-w-3xl leading-relaxed">
            Point an OpenAI-compatible, Responses API, or Anthropic Messages
            client at this server. Snippets below are pre-filled with your
            loaded model and{" "}
            <span className="numeric">{ctxTokens.toLocaleString()}</span>
            -token KV capacity.
          </CardDescription>
        </CardHeader>
        <CardContent>
          <div className="connect-endpoints-bar">
            <div className="connect-endpoint-item">
              <span>OpenAI Base URL (/v1/chat/completions, /v1/responses)</span>
              <code>{base}/v1</code>
            </div>
            <div className="connect-endpoint-item">
              <span>Anthropic Base URL (/v1/messages — no /v1 suffix)</span>
              <code>{base}</code>
            </div>
            <div className="connect-endpoint-item">
              <span>Loaded Model ID</span>
              <code>{activeModel}</code>
            </div>
          </div>

          <Tabs defaultValue="claude-code" className="mt-6 gap-5">
            <TabsList
              aria-label="Coding agent integrations"
              className="h-auto! max-w-full flex-wrap justify-start gap-1"
            >
              {guides.map((guide) => (
                <TabsTrigger
                  key={guide.id}
                  value={guide.id}
                  className="min-h-9 flex-none px-3"
                >
                  {guide.title}
                </TabsTrigger>
              ))}
            </TabsList>
            {guides.map((guide) => (
              <TabsContent key={guide.id} value={guide.id} className="min-w-0">
                <div className="connect-tab-meta">
                  <Badge variant="secondary" className="whitespace-normal">
                    {guide.protocol}
                  </Badge>
                  <p className="text-sm leading-relaxed text-muted-foreground">
                    {guide.summary}
                  </p>
                </div>
                <div className="connect-snippets-grid">
                  {guide.snippets.map((s) => (
                    <CopyCodeBlock
                      key={s.label}
                      label={s.label}
                      code={s.code}
                    />
                  ))}
                </div>
              </TabsContent>
            ))}
          </Tabs>
        </CardContent>
      </Card>

      <div className="connect-grid">
        <Card
          role="region"
          aria-labelledby="monitoring-title"
          className="min-w-0"
        >
          <CardHeader>
            <span className="eyebrow">OBSERVABILITY</span>
            <CardTitle>
              <h2 id="monitoring-title" className="text-xl font-semibold">
                Use your own monitoring.
              </h2>
            </CardTitle>
          </CardHeader>
          <CardContent className="space-y-4 text-sm leading-relaxed text-muted-foreground [&_pre]:overflow-x-auto [&_a]:underline [&_a]:underline-offset-4">
            <p>
              Scrape <a href={apiUrl("/metrics", basePath)}>/metrics</a> with
              Prometheus, or consume the same counters and histogram buckets as
              JSON at{" "}
              <a href={apiUrl("/api/metrics", basePath)}>/api/metrics</a>. This
              dashboard keeps up to five minutes of history in this tab; use an
              external collector for persistence.
            </p>
            <p id="prometheus-caption" className="text-xs">
              Prometheus scrape config
            </p>
            <pre
              tabIndex={0}
              aria-labelledby="prometheus-caption"
              className="rounded-md border bg-background p-4 text-xs leading-relaxed text-foreground"
            >{`scrape_configs:\n  - job_name: warp34\n    scrape_interval: 10s${basePath ? `\n    metrics_path: ${basePath}/metrics` : ""}\n    static_configs:\n      - targets: ['${window.location.host}']`}</pre>
          </CardContent>
        </Card>
        <Card
          role="region"
          aria-labelledby="security-title"
          className="min-w-0"
        >
          <CardHeader>
            <span className="eyebrow">EXPOSURE &amp; AUTHENTICATION</span>
            <CardTitle>
              <h2 id="security-title" className="text-xl font-semibold">
                Keep your endpoint private.
              </h2>
            </CardTitle>
          </CardHeader>
          <CardContent className="space-y-4 text-sm leading-relaxed text-muted-foreground [&_pre]:overflow-x-auto [&_a]:underline [&_a]:underline-offset-4">
            <p>
              API-key authentication is optional. When enabled, configure your
              client with the deployment’s key (Bearer authorization or
              x-api-key). The dashboard, metrics, and health endpoints remain
              public. The server binds to 127.0.0.1 by default. Restrict network
              access or use an authenticated TLS reverse proxy to protect the
              whole service. Overview and Connect are read-only; Playground
              requests require the same configured API key as other clients.
              Playground displays prompts and responses in this browser tab. Use
              --no-webui to disable these pages and assets; metrics and health
              remain available.
            </p>
            <p id="auth-caption" className="text-xs">
              Start server with API key authentication
            </p>
            <pre
              tabIndex={0}
              aria-labelledby="auth-caption"
              className="rounded-md border bg-background p-4 text-xs leading-relaxed text-foreground"
            >{`export WARP34_API_KEY="your-secret-key"\nwarp34 serve "${activeModel}" -c 64k --api-key-env WARP34_API_KEY`}</pre>
          </CardContent>
        </Card>
      </div>
    </>
  );
}

function titleFromPathname(pathname: string): string {
  if (pathname.startsWith("/playground")) return "warp34 · Playground";
  if (pathname.startsWith("/connect")) return "warp34 · Connect";
  return "warp34 · Overview";
}

function DashboardShell({
  state,
  previewLink = false,
}: {
  state: MetricsState;
  previewLink?: boolean;
}) {
  const location = useLocation();
  const latest = state.history.at(-1);
  const isImageModel = isQwenImageModel(
    latest?.model,
    latest?.config.kv_format,
  );

  useEffect(() => {
    document.title = titleFromPathname(location.pathname);
  }, [location.pathname]);

  return (
    <div className="app-shell">
      <a className="skip-link" href="#main">
        Skip to content
      </a>
      <header className="topbar">
        <Link className="brand" to="/" aria-label="warp34 home">
          <img
            src={warp34Logo}
            alt="warp34"
            className="brand-logo"
            width={110}
            height={48}
          />
        </Link>
        <div className="topbar-right">
          {previewLink && (
            <a className="text-xs underline" href="/preview.html">
              Preview with data
            </a>
          )}
          <span className="uptime">
            Uptime <b>{latest ? uptime(latest.uptime_seconds) : "—"}</b>
          </span>
          <Status state={state} />
        </div>
      </header>
      <nav className="app-nav" aria-label="Main navigation">
        <NavLink to="/" end>
          <LayoutDashboard className="mr-2 size-4" aria-hidden="true" />{" "}
          Overview
        </NavLink>
        <NavLink to="/playground">
          <SquareTerminal className="mr-2 size-4" aria-hidden="true" />{" "}
          Playground
        </NavLink>
        <NavLink to="/connect">
          <Plug className="mr-2 size-4" aria-hidden="true" /> Connect
        </NavLink>
        <span className="nav-label">INFERENCE CONSOLE</span>
      </nav>
      <main id="main" tabIndex={-1}>
        <Routes>
          <Route path="/" element={<Overview state={state} />} />
          <Route
            path="/playground"
            element={
              <Playground
                model={latest?.model ?? null}
                routerEnabled={Boolean(latest?.cascade_router)}
                imageMode={isImageModel}
                loraAdapters={latest?.config.lora_adapters}
                maxContextTokens={
                  latest?.config.max_model_len ??
                  (latest?.pools.kv.capacity
                    ? latest.pools.kv.capacity * 16
                    : null)
                }
              />
            }
          />
          <Route
            path="/playground/:endpointId"
            element={
              <Playground
                model={latest?.model ?? null}
                routerEnabled={Boolean(latest?.cascade_router)}
                imageMode={isImageModel}
                loraAdapters={latest?.config.lora_adapters}
                maxContextTokens={
                  latest?.config.max_model_len ??
                  (latest?.pools.kv.capacity
                    ? latest.pools.kv.capacity * 16
                    : null)
                }
              />
            }
          />
          <Route
            path="/connect"
            element={
              <ConnectionGuide
                model={latest?.model ?? null}
                kvPages={latest?.pools.kv.capacity ?? null}
                maxModelLen={latest?.config.max_model_len ?? null}
              />
            }
          />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </main>
    </div>
  );
}

export function Dashboard({
  state,
  initialEntries,
}: {
  state: MetricsState;
  initialEntries?: string[];
}) {
  if (initialEntries) {
    return (
      <MemoryRouter initialEntries={initialEntries}>
        <DashboardShell state={state} />
      </MemoryRouter>
    );
  }
  const basename = detectBasePath();
  return (
    <BrowserRouter basename={basename || undefined}>
      <DashboardShell state={state} previewLink={import.meta.env.DEV} />
    </BrowserRouter>
  );
}

export default function App() {
  return <Dashboard state={useMetrics()} />;
}
