import { expect, test } from "@playwright/test";

test.describe("DSRT AI — Noitra V5 Dynamic Token Compression", () => {
  test("H05/H09/H10: renders Visualizer & Telemetry, presets, perturbations, zero external egress", async ({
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
    await expect(page.getByText("DSRT AI — Noitra V5 Dynamic Token Compression")).toBeVisible();
    await expect(page.getByTestId("runtime-mode-badge")).toContainText(/In-Browser ONNX INT8|Fixture Mode/);
    await expect(page.getByTestId("model-metadata-pill")).toBeVisible();

    // Wait for initial inspection results in Visualizer & Telemetry
    await expect(page.getByTestId("hnet-chunk-pill").first()).toBeVisible({ timeout: 30_000 });
    await expect(page.getByTestId("bpe-token-pill").first()).toBeVisible();
    await expect(page.getByTestId("kpi-chunks-vs-bpe")).toBeVisible();
    await expect(page.getByTestId("kpi-bypass-percent")).toBeVisible();
    await expect(page.getByTestId("kpi-compute-savings")).toBeVisible();

    // Byte-Grid Inspector toggle open & close
    await page.getByRole("button", { name: /Show Byte-Grid Inspector/i }).click();
    await expect(page.getByTestId("byte-grid-inspector")).toBeVisible();
    await page.getByRole("button", { name: /Hide Byte-Grid Inspector/i }).click();
    await expect(page.getByTestId("byte-grid-inspector")).toBeHidden();

    // Exercise all presets + verify Hindi UTF-8 reconstruction (H05)
    for (const presetLabel of ["Python Code", "JSON Payload", "Bengali (UTF-8)", "Chinese (UTF-8)", "Hindi (UTF-8)"]) {
      await page.getByRole("button", { name: presetLabel }).click();
      await expect(page.getByTestId("hnet-chunk-pill").first()).toBeVisible();
    }
    await expect(page.getByTestId("hnet-chunks-track")).toContainText("भ");
    const chunkTexts = await page
      .locator('[data-testid="hnet-chunk-pill"]')
      .evaluateAll((els) => els.map((el) => el.getAttribute("data-chunk-text") ?? ""));
    const joinedHindi = chunkTexts.join("");
    expect(joinedHindi).toContain("भारत");
    expect(joinedHindi).not.toContain("\uFFFD");

    // Perturbation pills -> Noise & Typo Compression Stability card expands and collapses
    await page.getByRole("button", { name: "Remove Spaces" }).click();
    await expect(page.getByTestId("perturbation-delta-card")).toBeVisible({ timeout: 15_000 });
    await page.getByRole("button", { name: "Random Case" }).click();
    await expect(page.getByTestId("perturbation-delta-card")).toContainText("random_case");
    await page.getByRole("button", { name: "None" }).click();
    await expect(page.getByTestId("perturbation-delta-card")).toBeHidden();

    // Benchmark All Presets & Training Convergence Curve toggle
    await page.getByRole("button", { name: "Benchmark All Presets" }).click();
    await expect(page.getByRole("button", { name: "Benchmark All Presets" })).toBeEnabled({ timeout: 30_000 });
    await page.getByRole("button", { name: /Training Convergence Curve/i }).click();
    await expect(page.getByTestId("training-convergence-chart")).toBeVisible();
    await page.getByRole("button", { name: /Training Convergence Curve/i }).click();
    await expect(page.getByTestId("training-convergence-chart")).toBeHidden();

    // H09: Zero external network egress in offline mode
    expect(externalRequests).toEqual([]);
  });

  test("LLM API Key Vault (/api/llm/keys), provider controls, custom model, and live token comparison", async ({
    page,
  }) => {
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

    await page.goto("/");
    await expect(page.getByTestId("hnet-chunk-pill").first()).toBeVisible({ timeout: 30_000 });

    // Switching to Live LLM API auto-opens API Key Vault when unconfigured
    await page.getByRole("button", { name: "Live LLM API" }).click();
    await expect(page.getByTestId("llm-api-vault")).toBeVisible();

    for (const label of ["Gemini", "Claude (Anthropic)", "ChatGPT (OpenAI)", "Groq", "OpenRouter"]) {
      await page.getByRole("button", { name: label }).click();
    }

    await page.getByLabel(/Target Model/i).selectOption("__custom__");
    const customInput = page.getByLabel("Custom model ID");
    await expect(customInput).toBeVisible();
    await customInput.fill("openrouter/free");

    // Paste key and click Measure with LLM API -> auto-saves to HttpOnly vault and updates Track B + Telemetry
    const dummySecret = "sk-or-v1-autosave998877";
    await page.getByLabel("OpenRouter API Key").fill(dummySecret);
    await page.getByRole("button", { name: "Measure with LLM API" }).click();

    await expect(page.getByTestId("llm-api-track-b")).toBeVisible({ timeout: 15_000 });
    await expect(page.getByTestId("llm-api-track-b")).toContainText("29 tokens");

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

    // Perturbation in Live LLM API mode displays API Token Inflation card
    await page.getByRole("button", { name: "Remove Spaces" }).click();
    await expect(page.getByTestId("perturbation-delta-card")).toContainText("OpenRouter API Token Inflation");

    await page.getByRole("button", { name: "Clear" }).click();
    await expect(page.getByTestId("llm-key-status-msg")).toContainText("Cleared OpenRouter key");
  });
});
