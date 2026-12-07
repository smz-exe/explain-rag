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

async function mockAtlas(page: Page, atlas = { embeddings, clusters }) {
  await page.route("**/papers/embeddings", (route) =>
    route.fulfill({ status: 200, json: atlas.embeddings })
  );
  await page.route("**/papers/clusters", (route) =>
    route.fulfill({ status: 200, json: atlas.clusters })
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

// The view recentres the papers and scales them to a radius of 3, then floats
// each label 0.25 above its cluster. Papers at ±[5, 4.75, 5] end up with
// their labels on one ray from the camera, which starts at [5, 5, 5], so the
// two labels overlap on screen: 01 about 5.5 units away, 02 about 11.5.
const lineOfSight = {
  embeddings: {
    papers: [
      {
        paper_id: "near",
        arxiv_id: "2301.00011",
        title: "Paper Near the Camera",
        coords: [5, 4.75, 5],
        cluster_id: 0,
        chunk_count: 10,
      },
      {
        paper_id: "far",
        arxiv_id: "2301.00012",
        title: "Paper Far from the Camera",
        coords: [-5, -4.75, -5],
        cluster_id: 1,
        chunk_count: 10,
      },
    ],
    computed_at: "2026-01-01T00:00:00Z",
  },
  clusters: {
    clusters: [
      { id: 0, label: "Nearby", paper_ids: ["near"] },
      { id: 1, label: "Faraway", paper_ids: ["far"] },
    ],
  },
};

/** Number of the label drawn on top at the centre of the given label. */
const labelOnTopAt = (page: Page, number: string) =>
  page.evaluate((n) => {
    const box = document
      .querySelector(`[data-cluster-label="${n}"]`)
      ?.getBoundingClientRect();
    if (!box) return null;
    const hit = document.elementFromPoint(
      box.x + box.width / 2,
      box.y + box.height / 2
    );
    return (
      hit
        ?.closest("[data-cluster-label]")
        ?.getAttribute("data-cluster-label") ?? null
    );
  }, number);

const stackLevel = (page: Page, number: string) =>
  label(page, number).evaluate((element) =>
    Number(getComputedStyle(element).zIndex)
  );

test.describe("Research Atlas label depth", () => {
  test.use({ viewport: { width: 1280, height: 800 } });

  test.beforeEach(async ({ page }, testInfo) => {
    // The 3D view is desktop only
    if (testInfo.project.name.toLowerCase().includes("mobile")) {
      testInfo.skip();
      return;
    }
    await mockAtlas(page, lineOfSight);
    await page.goto("/");
    await expect(label(page, "01")).toBeVisible();
    await expect(label(page, "02")).toBeVisible();
  });

  test("a label nearer the camera is drawn over a farther one", async ({
    page,
  }) => {
    // Cluster 01 is nearer but comes first in the DOM, so DOM order alone
    // would draw 02 on top
    await expect.poll(() => labelOnTopAt(page, "02")).toBe("01");
  });

  test("the order follows the camera as the view turns", async ({ page }) => {
    await expect
      .poll(
        async () =>
          (await stackLevel(page, "01")) > (await stackLevel(page, "02"))
      )
      .toBe(true);

    // Half a turn around the vertical axis puts cluster 02 nearer the camera.
    // OrbitControls turns a full circle per drag of one canvas height;
    // start the drag clear of the labels, which sit at the canvas centre.
    const canvas = page.locator("canvas");
    const box = await canvas.boundingBox();
    if (!box) throw new Error("canvas not laid out");
    const startX = box.x + box.width * 0.2;
    const startY = box.y + box.height * 0.8;
    await page.mouse.move(startX, startY);
    await page.mouse.down();
    await page.mouse.move(startX + box.height / 2, startY, { steps: 20 });
    await page.mouse.up();

    await expect
      .poll(
        async () =>
          (await stackLevel(page, "02")) > (await stackLevel(page, "01"))
      )
      .toBe(true);
  });

  test("a focused label stays on top of nearer ones", async ({ page }) => {
    await header(page, /cluster: Faraway/).hover();
    await expect(label(page, "02")).toHaveAttribute("data-focused", "true");

    await expect.poll(() => labelOnTopAt(page, "01")).toBe("02");
  });
});
