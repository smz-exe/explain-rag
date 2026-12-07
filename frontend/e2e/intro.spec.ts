import { test, expect } from "@playwright/test";
import { exampleQuestions, site } from "../src/lib/site";

// What a first-time visitor needs: what this is, where the code lives, and
// something to ask without having to think of a question.

const mockEmbeddingsResponse = {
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

const mockClustersResponse = {
  clusters: [{ id: 0, label: "Transformer Models", paper_ids: ["paper-1"] }],
};

const mockQueryResponse = {
  query_id: "test-uuid-123",
  share_token: "test-share-token",
  faithfulness_status: "completed",
  question: exampleQuestions[0],
  answer: "Retrieval gives the model text to cite [1].",
  citations: [{ claim: "Retrieval", chunk_ids: ["chunk-1"], confidence: 0.9 }],
  retrieved_chunks: [
    {
      chunk_id: "chunk-1",
      rank: 1,
      content: "Retrieval-augmented models condition on retrieved text...",
      paper_title: "Attention Is All You Need",
      similarity_score: 0.9,
      rerank_score: null,
    },
  ],
  faithfulness: { score: 1, claims: [] },
  trace: {
    embedding_time_ms: 10,
    retrieval_time_ms: 100,
    reranking_time_ms: null,
    generation_time_ms: 3000,
    faithfulness_time_ms: 2000,
    total_time_ms: 5110,
  },
};

test.describe("First visit", () => {
  test.use({ viewport: { width: 390, height: 844 } });

  test.beforeEach(async ({ page }) => {
    await page.route("**/papers/embeddings", (route) =>
      route.fulfill({ json: mockEmbeddingsResponse })
    );
    await page.route("**/papers/clusters", (route) =>
      route.fulfill({ json: mockClustersResponse })
    );
  });

  test("says what the app is and links to its source", async ({ page }) => {
    await page.goto("/");

    await expect(
      page.getByRole("heading", { level: 1, name: site.name })
    ).toBeVisible();
    await expect(page.getByText(site.tagline)).toBeVisible();
    await expect(page.getByRole("link", { name: /github/i })).toHaveAttribute(
      "href",
      site.repoUrl
    );
  });

  test("asks an example question in one click", async ({ page }) => {
    let sentQuestion: string | undefined;
    await page.route("**/query", async (route) => {
      sentQuestion = route.request().postDataJSON().question;
      await route.fulfill({ json: mockQueryResponse });
    });

    await page.goto("/");
    await page
      .getByRole("button", { name: exampleQuestions[0] })
      .first()
      .click();

    await expect(
      page.getByText(/Retrieval gives the model/).first()
    ).toBeVisible({ timeout: 10000 });
    expect(sentQuestion).toBe(exampleQuestions[0]);
    // The suggestions are for the empty page only
    await expect(
      page.getByRole("button", { name: exampleQuestions[1] })
    ).toHaveCount(0);
  });
});
