// Installed by multiplex into ~/.pi/agent/extensions/ — do not edit by hand.
//
// Registers whatever model a local multiplex server is currently serving as the
// "multiplex" provider. pi awaits this factory during startup, so the model is
// visible to /model and --list-models. Servers that are not running are skipped
// silently; run /reload after starting or switching one.
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

const PORTS = (process.env.MULTIPLEX_PORTS ?? "8000")
  .split(",")
  .map((entry) => entry.trim())
  .filter(Boolean);

// /v1/models carries OpenAI's required fields plus context_length (the
// server's --context-length); everything else is a default here.
type ServedModel = { id: string; context_length?: number };

// Only for a server too old to report context_length.
const FALLBACK_CONTEXT_WINDOW = 65536;

async function fetchServed(port: string) {
  const baseUrl = `http://127.0.0.1:${port}/v1`;
  const response = await fetch(`${baseUrl}/models`, {
    signal: AbortSignal.timeout(2000),
  });
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  const payload = (await response.json()) as { data?: ServedModel[] };
  return (payload.data ?? []).map((served) => ({ served, baseUrl }));
}

export default async function (pi: ExtensionAPI) {
  const settled = await Promise.allSettled(PORTS.map(fetchServed));
  const found = settled.flatMap((entry) => (entry.status === "fulfilled" ? entry.value : []));
  if (found.length === 0) return;

  pi.registerProvider("multiplex", {
    name: "multiplex (local)",
    baseUrl: found[0]!.baseUrl,
    apiKey: "local",
    api: "openai-completions",
    models: found.map(({ served, baseUrl }) => {
      return {
        id: served.id,
        // Distinct ports serving the same model id would otherwise be
        // indistinguishable in /model.
        name: PORTS.length > 1 ? `${served.id} (${new URL(baseUrl).port})` : served.id,
        baseUrl,
        reasoning: true,
        input: ["text"],
        cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
        contextWindow: served.context_length ?? FALLBACK_CONTEXT_WINDOW,
        // Covers thinking plus the visible answer. pi also gives compaction
        // summaries this cap, and with thinking on 8192 ran out mid-summary
        // on long sessions. 16384 matches pi's default reserveTokens.
        maxTokens: 16384,
        compat: {
          // multiplex maps "developer" to "system" itself, but says so here so
          // pi does not depend on that normalization.
          supportsDeveloperRole: false,
          // Thinking is negotiated through reasoning_effort / enable_thinking on
          // the request body (server.py:_enable_thinking_from_body).
          supportsReasoningEffort: true,
          thinkingFormat: "qwen",
          maxTokensField: "max_tokens",
          // multiplex sends a usage chunk for stream_options.include_usage.
          supportsUsageInStreaming: true,
        },
      };
    }),
  });

  // Footer speed, measured here: output tokens (the server's usage) over the
  // time from the first streamed delta to the end, so prompt reading shows up
  // separately as ttft. An agent turn starts the next request right after a
  // reply ends, so the last reply's stats stay on the line in every phase.
  let start = 0;
  let first = 0;
  let last = "";
  const show = (ctx: any, phase: string) =>
    ctx.ui.setStatus("multiplex", `multiplex ▸ ${phase}${last ? ` · last ${last}` : ""}`);
  pi.on("message_start", async (event: any, ctx: any) => {
    if (event.message?.role !== "assistant" || !ctx.hasUI) return;
    if (ctx.model?.provider !== "multiplex") return;
    start = Date.now();
    first = 0;
    show(ctx, "reading prompt…");
  });
  pi.on("message_update", async (_event: any, ctx: any) => {
    if (!start || first || !ctx.hasUI) return;
    first = Date.now();
    show(ctx, `generating (ttft ${((first - start) / 1000).toFixed(1)}s)`);
  });
  pi.on("message_end", async (event: any, ctx: any) => {
    if (!start || event.message?.role !== "assistant" || !ctx.hasUI) return;
    const end = Date.now();
    const out = event.message.usage?.output ?? 0;
    const ttft = ((first || end) - start) / 1000;
    const decode = first ? (end - first) / 1000 : 0;
    const speed = out && decode > 0 ? `${(out / decode).toFixed(1)} tok/s` : "? tok/s";
    last = `${speed} · ttft ${ttft.toFixed(1)}s · out ${out}`;
    show(ctx, "idle");
    start = 0;
  });
}
