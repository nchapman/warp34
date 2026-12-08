import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { Chart, normalizeChartPoints } from "./Chart";

describe("chart observations", () => {
  it("preserves zeros, explicit gaps and the eight-second boundary without inventing values", () => {
    expect(
      normalizeChartPoints([
        { time: 0, value: 0 },
        { time: 8, value: 2 },
        { time: 17, value: 3 },
        { time: 19, value: NaN },
        { time: 21, value: Infinity },
        { time: 23, value: null },
      ]),
    ).toEqual([
      { time: 0, value: 0 },
      { time: 8, value: 2 },
      { time: 12.5, value: null },
      { time: 17, value: 3 },
      { time: 19, value: null },
      { time: 21, value: null },
      { time: 23, value: null },
    ]);
  });
  it("bounds the window and discards nonfinite times", () => {
    expect(
      normalizeChartPoints([
        { time: 0, value: 7 },
        { time: NaN, value: 8 },
        { time: 301, value: 0 },
      ]),
    ).toEqual([{ time: 301, value: 0 }]);
  });
  it("shows collecting state without fake observations", () => {
    const { container } = render(
      <Chart points={[]} label="Throughput" unit="tok/s" />,
    );
    expect(screen.getByRole("img")).toHaveAccessibleName(
      /Collecting observations.*Latest observation unavailable/,
    );
    expect(screen.getByText("Collecting observations")).toBeVisible();
    expect(container.querySelectorAll(".recharts-line-dot")).toHaveLength(0);
    expect(container.querySelector("style")).toBeNull();
  });
  it("does not present a stale sample as latest and draws linear disconnected traces", () => {
    const { container } = render(
      <Chart
        points={[
          { time: 100, value: 0 },
          { time: 102, value: 2 },
          { time: 120, value: 3 },
          { time: 122, value: 4 },
          { time: 124, value: null },
        ]}
        label="Throughput"
        unit="tok/s"
        compact
      />,
    );
    expect(screen.getByRole("img")).toHaveAccessibleName(
      /Latest observation unavailable.*Peak 4 tok\/s/,
    );
    const path = container
      .querySelector(".recharts-line-curve")
      ?.getAttribute("d");
    expect(path?.match(/M/g)).toHaveLength(2);
    expect(path).not.toMatch(/[CQ]|NaN/);
    expect(container.querySelector('[data-slot="chart"]')).toHaveStyle({
      height: "130px",
      "--color-value": "var(--chart-1)",
    });
    expect(container.querySelector("style")).toBeNull();
    expect(screen.getByText("5 minutes ago")).toBeInTheDocument();
    expect(screen.getByText("Now")).toBeInTheDocument();
  });
  it("plots optional request counts on a separate integer scale without joining gaps", async () => {
    const points = [
      { time: 10, value: 0.5, requests: 0 },
      { time: 12, value: 1, requests: 1 },
      { time: 22, value: 2, requests: 3 },
      { time: 24, value: null, requests: 2 },
      { time: 26, value: 1, requests: NaN },
      { time: 28, value: 1, requests: 2 },
      { time: 30, value: 1, requests: 1 },
      { time: 32, value: 1 },
    ];
    const props = { points, label: "Latency", unit: "ms" };
    const { container, rerender } = render(<Chart {...props} showRequests />);
    const lines = container.querySelectorAll(".recharts-line-curve");
    expect(lines).toHaveLength(1);
    const bars = container.querySelectorAll(".recharts-bar-rectangle");
    // Zero-count samples draw no bar; the five positive counts do.
    expect(bars).toHaveLength(5);
    const axes = container.querySelectorAll(".recharts-yAxis");
    expect(axes).toHaveLength(2);
    const ticks = Array.from(
      container
        .querySelectorAll(".recharts-yAxis-tick-labels")[1]
        .querySelectorAll("tspan"),
      (el) => el.textContent,
    );
    expect(ticks).toContain("3");
    expect(ticks).toContain("4");
    expect(ticks.every((text) => /^\d+$/.test(text ?? ""))).toBe(true);
    expect(screen.getByRole("img")).toHaveAccessibleName(
      /Latest 1 ms.*Requests.*Latest count unavailable.*Peak 3 requests/,
    );
    const application = screen.getByRole("application");
    fireEvent.focus(application);
    fireEvent.keyDown(application, { key: "ArrowRight" });
    expect(
      await screen.findByText(/Outstanding requests: \d+/),
    ).toBeInTheDocument();
    expect(screen.getByText(/Latency: .* ms/)).toBeInTheDocument();
    rerender(<Chart {...props} />);
    expect(container.querySelectorAll(".recharts-line-curve")).toHaveLength(1);
    expect(container.querySelectorAll(".recharts-bar-rectangle")).toHaveLength(
      0,
    );
    expect(container.querySelectorAll(".recharts-yAxis")).toHaveLength(1);
    expect(screen.getByRole("img")).not.toHaveAccessibleName(/requests/i);
  });
  it("shows the selected measurement and unit without a time header on keyboard focus", async () => {
    render(
      <Chart
        points={[
          { time: 7_776_100, value: 0 },
          { time: 7_776_102, value: 2 },
        ]}
        label="Throughput"
        unit="tok/s"
      />,
    );
    const application = screen.getByRole("application");
    expect(application.closest('[role="img"]')).toBeNull();
    expect(application).toHaveAttribute("tabindex", "0");
    fireEvent.focus(application);
    fireEvent.keyDown(application, { key: "ArrowRight" });
    await waitFor(() =>
      expect(screen.getByText(/Throughput: .*tok\/s/)).toBeInTheDocument(),
    );
    expect(
      screen.queryByText(/Engine uptime|Latest sample|before latest/i),
    ).toBeNull();
  });
});
