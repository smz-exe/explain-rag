import { test, expect, type Page } from "@playwright/test";

// The research page loads papers and clusters on mount. If either request
// fails, the page must say so: an empty or forever-loading panel looks like a
// broken demo, and hides whether the backend or the network is at fault.

const papersResponse = {
  papers: [
    {
      paper_id: "paper-1",
      arxiv_id: "2301.00001",
      title: "Attention Is All You Need",
      coords: [0.5, 0.3, 0.2],
      cluster_id: 0,
      chunk_count: 15,
    },
  ],
  computed_at: "2024-01-01T00:00:00Z",
};

const clustersResponse = {
  clusters: [{ id: 0, label: "Transformer Models", paper_ids: ["paper-1"] }],
};

const serverError = {
  status: 500,
  contentType: "application/json",
  body: JSON.stringify({
    error: "internal_error",
    message: "An unexpected error occurred. Please try again later.",
  }),
};

type Mode = "server-error" | "unreachable" | "ok";
type Endpoint = "embeddings" | "clusters";

async function routeSpaceApis(page: Page, mode: (endpoint: Endpoint) => Mode) {
  for (const [endpoint, pattern, okBody] of [
    ["embeddings", "**/papers/embeddings", papersResponse],
    ["clusters", "**/papers/clusters", clustersResponse],
  ] as const) {
    await page.route(pattern, async (route) => {
      const current = mode(endpoint);
      if (current === "unreachable") {
        await route.abort("failed");
      } else if (current === "server-error") {
        await route.fulfill(serverError);
      } else {
        await route.fulfill({
          status: 200,
          contentType: "application/json",
          body: JSON.stringify(okBody),
        });
      }
    });
  }
}

test.describe("Embedding space load errors (mobile)", () => {
  test.use({ viewport: { width: 390, height: 844 } });

  test("shows the server's message and a retry button on a 500", async ({
    page,
  }) => {
    await routeSpaceApis(page, () => "server-error");
    await page.goto("/");

    await expect(page.getByText(/Request Failed/i).first()).toBeVisible({
      timeout: 10000,
    });
    await expect(
      page.getByText(/unexpected error occurred/i).first()
    ).toBeVisible();
    await expect(
      page.getByRole("button", { name: /try again/i }).first()
    ).toBeVisible();
    await expect(
      page.getByText(/No papers in the collection yet/i)
    ).toHaveCount(0);
  });

  test("shows a connection error when the backend is unreachable", async ({
    page,
  }) => {
    await routeSpaceApis(page, () => "unreachable");
    await page.goto("/");

    await expect(page.getByText(/Connection Error/i).first()).toBeVisible({
      timeout: 10000,
    });
  });

  test("recovers when retry succeeds", async ({ page }) => {
    let mode: Mode = "server-error";
    await routeSpaceApis(page, () => mode);
    await page.goto("/");

    await expect(page.getByText(/Request Failed/i).first()).toBeVisible({
      timeout: 10000,
    });

    mode = "ok";
    await page
      .getByRole("button", { name: /try again/i })
      .first()
      .click();

    await expect(
      page.getByText("Attention Is All You Need").first()
    ).toBeVisible({ timeout: 10000 });
    await expect(page.getByText(/Request Failed/i)).toHaveCount(0);
  });

  test("reports a clusters-only failure instead of an empty list", async ({
    page,
  }) => {
    await routeSpaceApis(page, (endpoint) =>
      endpoint === "clusters" ? "server-error" : "ok"
    );
    await page.goto("/");

    await expect(page.getByText(/Request Failed/i).first()).toBeVisible({
      timeout: 10000,
    });
    await expect(
      page.getByRole("button", { name: /try again/i }).first()
    ).toBeVisible();
  });

  test("keeps loaded papers when a background refetch fails", async ({
    page,
  }) => {
    await page.clock.install();
    let mode: Mode = "ok";
    let failedEmbeddingRequests = 0;
    await routeSpaceApis(page, (endpoint) => {
      if (mode === "server-error" && endpoint === "embeddings") {
        failedEmbeddingRequests += 1;
      }
      return mode;
    });
    await page.goto("/");

    await expect(
      page.getByText("Attention Is All You Need").first()
    ).toBeVisible({ timeout: 10000 });

    // Let the data go stale, then refocus the tab so React Query refetches
    // (its focus manager listens for visibilitychange on window)
    mode = "server-error";
    await page.clock.fastForward("02:00");
    await page.evaluate(() =>
      window.dispatchEvent(new Event("visibilitychange"))
    );
    await expect.poll(() => failedEmbeddingRequests).toBeGreaterThan(0);

    // The query retries once on a timer before it reports the error
    await page.clock.fastForward("00:10");
    await expect.poll(() => failedEmbeddingRequests).toBeGreaterThan(1);
    await page.clock.runFor(1000);

    await expect(
      page.getByText("Attention Is All You Need").first()
    ).toBeVisible();
    await expect(page.getByText(/Request Failed/i)).toHaveCount(0);
  });
});

test.describe("Embedding space load errors (desktop)", () => {
  test.use({ viewport: { width: 1440, height: 900 } });

  test("the visualization says it is unavailable instead of empty", async ({
    page,
  }) => {
    await routeSpaceApis(page, () => "server-error");
    await page.goto("/");

    await expect(page.getByText(/Embedding space unavailable/i)).toBeVisible({
      timeout: 10000,
    });
    await expect(
      page.getByText(/No papers in the collection yet/i)
    ).toHaveCount(0);
  });
});
