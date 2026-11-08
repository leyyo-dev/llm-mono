/**
 * The keys of a driver's tests from its own environment variables (`dsr.7.1`): every
 * `<PREFIX>_<FIELD>` that is set, by its field in camelCase (`LLM_OPENAI_API_KEY` -> `apiKey`,
 * `LLM_OPENAI_EMBEDDING_MODEL` -> `embeddingModel`). The values stay texts. A driver's suite runs
 * when the keys it needs are there and is skipped otherwise: `llmEnvOf('LLM_OPENAI')`.
 */
export function llmEnvOf(prefix: string): Readonly<Record<string, string>> {
  const start = `${prefix}_`;
  const found: Record<string, string> = {};
  for (const [key, value] of Object.entries(process.env)) {
    if (key.startsWith(start) && value !== undefined && value !== '') {
      const field = key
        .slice(start.length)
        .toLowerCase()
        .replace(/_([a-z0-9])/g, (_, c: string) => c.toUpperCase());
      found[field] = value;
    }
  }
  return found;
}
