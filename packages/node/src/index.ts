/**
 * @shobdo/node - Node.js local ONNX inference client & fail-closed mirror allowlist.
 */

export const ALLOWED_MODEL_HOSTS: ReadonlySet<string> = new Set([
  "huggingface.co",
  "github.com",
  "objects.githubusercontent.com",
  "release-assets.githubusercontent.com",
]);

export interface LocalServerClientOptions {
  readonly baseUrl?: string;
}

export function assertAllowedMirrorUrl(rawUrl: string): URL {
  const parsed = new URL(rawUrl);
  if (parsed.protocol !== "https:" || !ALLOWED_MODEL_HOSTS.has(parsed.hostname.toLowerCase())) {
    throw new Error(`Mirror URL rejected by HTTPS allowlist: ${rawUrl}`);
  }
  return parsed;
}

/** Zero-dep client for the local `shobdo serve` OpenAI-compatible HTTP daemon. */
export class ShobdoLocalClient {
  public readonly baseUrl: string;

  constructor(options: LocalServerClientOptions = {}) {
    this.baseUrl = (options.baseUrl ?? "http://127.0.0.1:8080").replace(/\/+$/, "");
  }

  async health(): Promise<{ status: string; version: string }> {
    const res = await fetch(`${this.baseUrl}/health`);
    if (!res.ok) throw new Error(`Health check failed: HTTP ${res.status}`);
    return (await res.json()) as { status: string; version: string };
  }

  async speakWav(input: string, voice = "female", speed = 1.0): Promise<ArrayBuffer> {
    const res = await fetch(`${this.baseUrl}/v1/audio/speech`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ input, voice, speed }),
    });
    if (!res.ok) throw new Error(`TTS failed: HTTP ${res.status}`);
    return res.arrayBuffer();
  }

  async runSense(text: string, mode = "<bn>"): Promise<string> {
    const res = await fetch(`${this.baseUrl}/v1/sense`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, mode }),
    });
    if (!res.ok) throw new Error(`Sense failed: HTTP ${res.status}`);
    const data = (await res.json()) as { output: string };
    return data.output;
  }

  async transcribeAudio(wavBytes: Uint8Array, language = "bn"): Promise<{ text: string; language: string }> {
    const res = await fetch(`${this.baseUrl}/v1/audio/transcriptions`, {
      method: "POST",
      headers: { "Content-Type": "application/octet-stream", "X-Shobdo-Language": language },
      body: wavBytes,
    });
    if (!res.ok) throw new Error(`Transcription failed: HTTP ${res.status}`);
    return (await res.json()) as { text: string; language: string };
  }

  async ocrImage(imageBytes: Uint8Array): Promise<{ text: string; lines: Array<{ text: string; conf: number }> }> {
    const res = await fetch(`${this.baseUrl}/v1/ocr`, {
      method: "POST",
      headers: { "Content-Type": "application/octet-stream" },
      body: imageBytes,
    });
    if (!res.ok) throw new Error(`OCR failed: HTTP ${res.status}`);
    return (await res.json()) as { text: string; lines: Array<{ text: string; conf: number }> };
  }
}
