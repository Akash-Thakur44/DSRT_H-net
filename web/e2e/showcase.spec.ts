import { expect, test } from "@playwright/test";

test.describe("DSRT-HNet-0.02B V5 Preview Showcase", () => {
  test("H09/H10: renders all 5 panels, training chart, zero external egress, and conditional streaming", async ({
    page,
  }) => {
    const externalRequests: string[] = [];
    await page.route("**/*", (route) => {
      const url = route.request().url();
      const isLocal =
        url.startsWith("http://127.0.0.1") ||
        url.startsWith("http://localhost") ||
        url.startsWith("data:") ||
        url.startsWith("blob:");
      if (!isLocal) {
        externalRequests.push(url);
        return route.abort();
      }
      return route.continue();
    });

    await page.goto("/");

    // Honest experimental preview banner & header metadata
    await expect(page.getByText("DSRT-HNet-0.02B — Upcoming V5 Architecture Preview (Experimental Toy Model)")).toBeVisible();
    await expect(page.getByTestId("runtime-mode-badge")).toBeVisible();
    await expect(page.getByTestId("model-metadata-pill")).toBeVisible();

    // Wait for initial inspection results (Panel 2 & Panel 4)
    await expect(page.getByTestId("hnet-chunk-pill").first()).toBeVisible({ timeout: 30_000 });
    await expect(page.getByTestId("bpe-token-pill").first()).toBeVisible();
    await expect(page.getByTestId("kpi-chunks-vs-bpe")).toBeVisible();
    await expect(page.getByTestId("kpi-bypass-percent")).toBeVisible();
    await expect(page.getByTestId("training-convergence-chart")).toBeVisible();

    // Toggle Byte-Grid Inspector
    await page.getByRole("button", { name: /Show Byte-Grid Inspector/i }).click();
    await expect(page.getByTestId("byte-grid-inspector")).toBeVisible();

    // Switch to Hindi preset and verify UTF-8 chunks reconstruct cleanly without U+FFFD (H05)
    await page.getByRole("button", { name: "Hindi (UTF-8)" }).click();
    await expect(page.getByTestId("hnet-chunks-track")).toContainText("भ");
    const chunkTexts = await page
      .locator('[data-testid="hnet-chunk-pill"]')
      .evaluateAll((els) => els.map((el) => el.getAttribute("data-chunk-text") ?? ""));
    const joinedHindi = chunkTexts.join("");
    expect(joinedHindi).toContain("भारत");
    expect(joinedHindi).not.toContain("\uFFFD");

    // Toggle perturbation -> Panel 3 Perturbation Resilience Delta Card auto-expands
    await page.getByRole("button", { name: "Remove Spaces" }).click();
    await expect(page.getByTestId("perturbation-delta-card")).toBeVisible({ timeout: 15_000 });

    // Panel 5: Streaming generation + Abort safety (H08) + subsequent run (H04)
    await page.getByRole("slider", { name: "Max Bytes" }).fill("32");
    await page.getByRole("button", { name: "Generate" }).click();
    await expect(page.getByTestId("streamed-output-box")).toBeVisible();

    // Stop mid-stream or wait for completion; first verify Stop works cleanly
    const stopBtn = page.getByRole("button", { name: "Stop" });
    if (await stopBtn.isEnabled()) {
      await stopBtn.click();
    }
    await expect(page.getByTestId("generate-done-summary")).toBeVisible({ timeout: 45_000 });

    // Subsequent run proves worker remains reusable after Stop (H04, H08)
    await page.getByRole("button", { name: "Generate" }).click();
    const summaryBox = page.getByTestId("generate-done-summary");
    await expect(summaryBox).toBeVisible({ timeout: 45_000 });
    await expect(page.getByRole("button", { name: "Generate" })).toBeEnabled({ timeout: 45_000 });

    const summaryText = await summaryBox.innerText();
    const match = summaryText.match(/(\d+)\s*\/\s*(\d+)/);
    expect(match).not.toBeNull();
    if (match) {
      const mainCalls = Number(match[1]);
      const totalProcessed = Number(match[2]);
      expect(mainCalls).toBeGreaterThan(0);
      expect(mainCalls).toBeLessThan(totalProcessed);
    }

    // Server-side API Key Vault round-trip (/api/llm/keys): stores key in HttpOnly cookie, never localStorage
    await page.getByRole("button", { name: "API Key Vault" }).click();
    await expect(page.getByTestId("llm-api-vault")).toBeVisible();
    const dummySecret = "sk-or-v1-demo9988776655";
    await page.getByLabel("OpenRouter API Key").fill(dummySecret);
    await page.getByRole("button", { name: "Save OpenRouter Key" }).click();
    await expect(page.getByTestId("llm-key-status-msg")).toContainText("Saved OpenRouter key");

    const vaultResp = await page.evaluate(async () => {
      const r = await fetch("/api/llm/keys");
      return { json: await r.json(), localKeys: Object.keys(localStorage) };
    });
    expect(vaultResp.localKeys).toEqual([]);
    expect(vaultResp.json.providers.openrouter.configured).toBe(true);
    expect(vaultResp.json.providers.openrouter.source).toBe("session");
    expect(JSON.stringify(vaultResp.json)).not.toContain(dummySecret);

    await page.getByRole("button", { name: "Clear" }).click();
    await expect(page.getByTestId("llm-key-status-msg")).toContainText("Cleared OpenRouter key");

    // H09: Zero external network egress
    expect(externalRequests).toEqual([]);
  });
});
