import { fireEvent, render, screen } from "@testing-library/react";
import { afterEach, expect, it } from "vitest";
import { Studio } from "./Studio";

afterEach(() => history.replaceState(null, "", "/"));

it("restores shared settings and changes the canvas without changing production routes", () => {
  history.replaceState(
    null,
    "",
    "/preview.html?scenario=router&samples=16&width=390",
  );
  render(<Studio />);
  const canvas = screen.getByTitle("Dashboard with synthetic metrics");
  expect(canvas).toHaveStyle({ width: "390px" });
  expect(canvas).toHaveAttribute("src", "?canvas=1&scenario=router&samples=16");
  fireEvent.change(screen.getByLabelText("Scenario"), {
    target: { value: "connecting" },
  });
  expect(screen.getByLabelText("History")).toBeDisabled();
  expect(new URL(location.href).searchParams.get("scenario")).toBe(
    "connecting",
  );
  fireEvent.change(screen.getByLabelText("Viewport"), {
    target: { value: "fluid" },
  });
  expect(canvas).toHaveStyle({ width: "100%" });
});

it("falls back to populated defaults for invalid shared settings", () => {
  history.replaceState(
    null,
    "",
    "/preview.html?scenario=oops&samples=-1&width=abc",
  );
  render(<Studio />);
  expect(screen.getByLabelText("Scenario")).toHaveValue("steady");
  expect(screen.getByLabelText("History")).toHaveValue("151");
  expect(screen.getByLabelText("Viewport")).toHaveValue("fluid");
});
