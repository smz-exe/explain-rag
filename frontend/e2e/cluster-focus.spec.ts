import { test, expect, type Page } from "@playwright/test";

// Clusters are told apart by number and position rather than colour: the
// list and the 3D view share a two-digit number, and pointing at a cluster
// in either one focuses it in both.

const embeddings = {
  papers: [
    {
      paper_id: "left",
      arxiv_id: "2301.00001",
      title: "Left Edge Paper",
      coords: [-1, 0, 0],
      cluster_id: 0,
      chunk_count: 10,
    },
    {
      paper_id: "middle",
      arxiv_id: "2301.00002",
      title: "Middle Paper",
      coords: [0.1, 0, 0],
      cluster_id: 0,
      chunk_count: 10,
    },
    {
      paper_id: "right",
      arxiv_id: "2301.00003",
      title: "Right Edge Paper",
      coords: [1, 0, 0],
      cluster_id: 0,
      chunk_count: 10,
    },
    {
      paper_id: "far",
      arxiv_id: "2301.00004",
      title: "Far Away Paper",
      coords: [0, 3, 3],
      cluster_id: 1,
      chunk_count: 10,
    },
  ],
  computed_at: "2026-01-01T00:00:00Z",
};

const clusters = {
  clusters: [
    {
      id: 0,
      label: "Attention heads · Layers",
      paper_ids: ["left", "middle", "right"],
    },
    { id: 1, label: "Retrieval", paper_ids: ["far"] },
  ],
};

async function mockAtlas(page: Page) {
  await page.route("**/papers/embeddings", (route) =>
    route.fulfill({ status: 200, json: embeddings })
  );
  await page.route("**/papers/clusters", (route) =>
    route.fulfill({ status: 200, json: clusters })
  );
}

// The desktop layout comes second in the DOM, so take the last match.
const header = (page: Page, name: RegExp) =>
  page.getByRole("button", { name }).last();
const label = (page: Page, number: string) =>
  page.locator(`[data-cluster-label="${number}"]`);

test.describe("Research Atlas cluster focus", () => {
  test.use({ viewport: { width: 1280, height: 800 } });

  test.beforeEach(async ({ page }, testInfo) => {
    // The 3D view is desktop only
    if (testInfo.project.name.toLowerCase().includes("mobile")) {
      testInfo.skip();
      return;
    }
    await mockAtlas(page);
    await page.goto("/");
  });

  test("numbers each cluster and names a paper near its centre", async ({
    page,
  }) => {
    const first = header(page, /cluster: Attention heads · Layers/);
    await expect(first).toContainText("01");
    await expect(first).toContainText("e.g. Middle Paper");

    // A one-paper cluster lists the paper itself, with no example line
    const second = header(page, /cluster: Retrieval/);
    await expect(second).toContainText("02");
    await expect(second).not.toContainText("e.g.");

    // The 3D view writes the same number and the label's lead term
    await expect(label(page, "01")).toHaveText("01Attention heads");
    await expect(label(page, "02")).toHaveText("02Retrieval");
  });

  test("pointing at a cluster in the list focuses it in the 3D view", async ({
    page,
  }) => {
    await header(page, /cluster: Attention heads/).hover();

    await expect(label(page, "01")).toHaveAttribute("data-focused", "true");
    await expect(label(page, "02")).not.toHaveAttribute("data-focused");

    // Leaving the list clears the focus
    await page.getByRole("heading", { name: "Query" }).hover();
    await expect(label(page, "01")).not.toHaveAttribute("data-focused");
  });

  test("keyboard focus on a cluster focuses it in the 3D view", async ({
    page,
  }) => {
    await header(page, /cluster: Retrieval/).focus();
    await expect(label(page, "02")).toHaveAttribute("data-focused", "true");

    await header(page, /cluster: Retrieval/).blur();
    await expect(label(page, "02")).not.toHaveAttribute("data-focused");
  });

  test("the pointer passing over the list does not drop keyboard focus", async ({
    page,
  }) => {
    await header(page, /cluster: Retrieval/).focus();

    // The pointer wins while it rests on another cluster...
    await header(page, /cluster: Attention heads/).hover();
    await expect(label(page, "01")).toHaveAttribute("data-focused", "true");

    // ...and the keyboard's cluster comes back when it leaves
    await page.getByRole("heading", { name: "Query" }).hover();
    await expect(label(page, "02")).toHaveAttribute("data-focused", "true");
  });

  test("a clicked header does not hold the focus once the pointer leaves", async ({
    page,
  }) => {
    await header(page, /cluster: Retrieval/).click();
    await expect(label(page, "02")).toHaveAttribute("data-focused", "true");

    await page.getByRole("heading", { name: "Query" }).hover();
    await expect(label(page, "02")).not.toHaveAttribute("data-focused");
  });

  test("pointing at a 3D label focuses its cluster in the list", async ({
    page,
  }) => {
    // Labels are placed once the 3D view has drawn a frame
    await expect(label(page, "02")).toBeVisible();
    await label(page, "02").hover();

    await expect(header(page, /cluster: Retrieval/)).toHaveAttribute(
      "data-focused",
      "true"
    );
    await expect(header(page, /cluster: Attention heads/)).not.toHaveAttribute(
      "data-focused"
    );
  });
});
