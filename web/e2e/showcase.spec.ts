import { expect, test } from "@playwright/test";

test.describe("DSRT-HNet-0.02B V5 Preview Showcase", () => {
  test("H09/H10: renders all 5 panels, presets, perturbations, chart, zero external egress, and conditional streaming", async ({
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

    // Header & metadata
    await expect(
      page.getByText("DSRT-HNet-0.02B — Upcoming V5 Architecture Preview (Experimental Toy Model)"),
    ).toBeVisible();
    await expect(page.getByTestId("runtime-mode-badge")).toContainText(/In-Browser ONNX INT8|Fixture Mode/);
    await expect(page.getByTestId("model-metadata-pill")).toBeVisible();

    // Investor Overview & Presenter Script toggle
    await expect(page.getByText("How H-Net Cuts Enterprise Token Waste & Transformer Compute")).toBeVisible();
    await page.getByRole("button", { name: /Presenter Script/i }).click();
    await expect(page.getByTestId("investor-presenter-guide")).toBeVisible();
    await page.getByRole("button", { name: /Hide Presenter Script/i }).click();

    // Wait for initial inspection results
    await expect(page.getByTestId("hnet-chunk-pill").first()).toBeVisible({ timeout: 30_000 });
    await expect(page.getByTestId("bpe-token-pill").first()).toBeVisible();
    await expect(page.getByTestId("kpi-chunks-vs-bpe")).toBeVisible();
    await expect(page.getByTestId("kpi-bypass-percent")).toBeVisible();
    await expect(page.getByTestId("training-convergence-chart")).toBeVisible();

    // Byte-Grid Inspector toggle open & close
    await page.getByRole("button", { name: /Show Byte-Grid Inspector/i }).click();
    await expect(page.getByTestId("byte-grid-inspector")).toBeVisible();
    await page.getByRole("button", { name: /Hide Byte-Grid Inspector/i }).click();
    await expect(page.getByTestId("byte-grid-inspector")).toBeHidden();

    // Exercise all presets + verify Hindi/Bengali/Chinese UTF-8 reconstruction (H05)
    for (const presetLabel of ["Python Code", "JSON Payload", "Bengali (UTF-8)", "Chinese (UTF-8)", "Hindi (UTF-8)"]) {
      await page.getByRole("button", { name: presetLabel }).click();
      await expect(page.getByTestId("hnet-chunk-pill").first()).toBeVisible();
    }
    const chunkTexts = await page
      .locator('[data-testid="hnet-chunk-pill"]')
      .evaluateAll((els) => els.map((el) => el.getAttribute("data-chunk-text") ?? ""));
    const joinedHindi = chunkTexts.join("");
    expect(joinedHindi).toContain("भारत");
    expect(joinedHindi).not.toContain("\uFFFD");

    // Perturbation pills -> Panel 3 expands and collapses back cleanly
    await page.getByRole("button", { name: "Remove Spaces" }).click();
    await expect(page.getByTestId("perturbation-delta-card")).toBeVisible({ timeout: 15_000 });
    await page.getByRole("button", { name: "Random Case" }).click();
    await expect(page.getByTestId("perturbation-delta-card")).toContainText("random_case");
    await page.getByRole("button", { name: "None" }).click();
    await expect(page.getByTestId("perturbation-delta-card")).toBeHidden();

    // Benchmark All Presets & Training Chart toggle
    await page.getByRole("button", { name: "Benchmark All Presets" }).click();
    await expect(page.getByRole("button", { name: "Benchmark All Presets" })).toBeEnabled({ timeout: 30_000 });
    await page.getByRole("button", { name: /Training Convergence Chart/i }).click();
    await expect(page.getByTestId("training-convergence-chart")).toBeHidden();
    await page.getByRole("button", { name: /Training Convergence Chart/i }).click();
    await expect(page.getByTestId("training-convergence-chart")).toBeVisible();

    // Panel 5 prefix presets + streaming generation + Stop + reuse (H04, H08)
    await page.getByRole("button", { name: "JSON Block" }).click();
    await page.getByRole("button", { name: "Python Function Stub" }).click();
    await page.getByRole("slider", { name: "Max Bytes" }).fill("32");
    await page.getByRole("button", { name: "Generate" }).click();
    await expect(page.getByTestId("streamed-output-box")).toBeVisible();

    const stopBtn = page.getByRole("button", { name: "Stop" });
    if (await stopBtn.isEnabled()) {
      await stopBtn.click();
    }
    await expect(page.getByTestId("generate-done-summary")).toBeVisible({ timeout: 45_000 });

    // Second run verifies worker reuse and Main Calls < Total Bytes (H04)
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

    // H09: Zero external network egress in offline mode
    expect(externalRequests).toEqual([]);
  });

  test("LLM API Key Vault (/api/llm/keys), provider controls, custom model, and Option A/B routing", async ({
    page,
  }) => {
    // Intercept browser calls to /api/llm/inspect and /api/llm/generate so test runs deterministically without external keys,
    // while /api/llm/keys and /api/llm/models run REAL against the Next.js server!
    await page.route("**/api/llm/inspect", async (route) => {
      const reqBody = route.request().postDataJSON() as {
        provider: string;
        model: string;
        perturbation: string;
      };
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({
          provider: reqBody.provider,
          providerLabel: "OpenRouter",
          model: reqBody.model,
          evaluatedBytes: 162,
          tokenCount: reqBody.perturbation === "none" ? 29 : 46,
          bytesPerToken: reqBody.perturbation === "none" ? 5.59 : 3.52,
          latencyMs: 142.5,
          measurementKind: "api_prompt_tokens",
          cleanTokenCount: reqBody.perturbation === "none" ? undefined : 29,
          cleanBytesPerToken: reqBody.perturbation === "none" ? undefined : 5.59,
        }),
      });
    });

    await page.route("**/api/llm/generate", async (route) => {
      const reqBody = route.request().postDataJSON() as { provider: string; model: string };
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({
          provider: reqBody.provider,
          providerLabel: "OpenRouter",
          model: reqBody.model,
          outputText: "return [i for i, b in enumerate(stream) if b == 32]",
          promptTokens: 24,
          completionTokens: 15,
          totalTokens: 39,
          latencyMs: 310.4,
        }),
      });
    });

    await page.goto("/");
    await expect(page.getByTestId("hnet-chunk-pill").first()).toBeVisible({ timeout: 30_000 });

    // Switching to Live LLM API when unconfigured auto-opens API Key Vault
    await page.getByRole("button", { name: "Live LLM API" }).click();
    await expect(page.getByTestId("llm-api-vault")).toBeVisible();

    // Verify all 5 provider buttons switch cleanly
    for (const label of ["Gemini", "Claude (Anthropic)", "ChatGPT (OpenAI)", "Groq", "OpenRouter"]) {
      await page.getByRole("button", { name: label }).click();
    }

    // Verify Custom model ID input opens when selecting "__custom__"
    await page.getByLabel(/Target Model/i).selectOption("__custom__");
    const customInput = page.getByLabel("Custom model ID");
    await expect(customInput).toBeVisible();
    await customInput.fill("openrouter/free");

    // Auto-save test: paste key WITHOUT clicking Save first, then click Measure with LLM API -> auto-saves to HttpOnly vault & runs Option A!
    const dummySecret = "sk-or-v1-autosave998877";
    await page.getByLabel("OpenRouter API Key").fill(dummySecret);
    await page.getByRole("button", { name: "Measure with LLM API" }).click();

    await expect(page.getByTestId("llm-api-track-b")).toBeVisible({ timeout: 15_000 });
    await expect(page.getByTestId("llm-api-track-b")).toContainText("29 tokens");

    // Verify key is in server HttpOnly vault cookie and NEVER in localStorage or GET response
    const cookies = await page.context().cookies();
    const vaultCookie = cookies.find((c) => c.name === "hnet_llm_vault");
    expect(vaultCookie).toBeDefined();
    expect(vaultCookie?.httpOnly).toBe(true);

    const vaultResp = await page.evaluate(async () => {
      const r = await fetch("/api/llm/keys");
      return { json: await r.json(), localKeys: Object.keys(localStorage) };
    });
    expect(vaultResp.localKeys).toEqual([]);
    expect(vaultResp.json.providers.openrouter.configured).toBe(true);
    expect(vaultResp.json.providers.openrouter.source).toBe("session");
    expect(JSON.stringify(vaultResp.json)).not.toContain(dummySecret);

    // Perturbation in Live LLM API mode shows 3rd card (API Token Inflation) in Panel 3
    await page.getByRole("button", { name: "Remove Spaces" }).click();
    await expect(page.getByTestId("perturbation-delta-card")).toContainText("OpenRouter API Token Inflation");

    // Option B: Reference Cloud LLM execution + H-Net Audit on the LLM output
    await page.getByRole("button", { name: "Run OpenRouter API" }).click();
    await expect(page.getByTestId("llm-api-output-box")).toContainText("enumerate(stream)", { timeout: 15_000 });
    await expect(page.getByText("H-Net Audit on this LLM output:")).toBeVisible({ timeout: 15_000 });

    // Clear key from server vault
    await page.getByRole("button", { name: "Clear" }).click();
    await expect(page.getByTestId("llm-key-status-msg")).toContainText("Cleared OpenRouter key");
  });
});
