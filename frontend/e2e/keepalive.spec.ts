import { test, expect } from "@playwright/test";

// /api/keepalive pings the backend for Vercel Schedules. On Vercel its
// schedule/v1beta trigger leaves it without a public URL; wherever it is
// reachable anyway (here, under next dev), a plain request must not run it.
test("the keepalive route refuses requests that are not schedule runs", async ({
  request,
}) => {
  const response = await request.post("/api/keepalive");

  expect(response.status()).toBe(400);
});
