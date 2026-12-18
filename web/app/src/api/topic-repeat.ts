export const REPEAT_JACCARD_THRESHOLD = 0.8;

export function normalizeTopic(topic: string): string {
  return topic
    .trim()
    .replace(/^(?:table\s+topics|topic)\s*:\s*/i, "")
    .toLowerCase()
    .replace(/[^a-z0-9 ]/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

export function topicWordSet(normalized: string): Set<string> {
  if (!normalized) return new Set();
  return new Set(normalized.split(" ").filter((word) => word.length > 0));
}

export function jaccardSimilarity(a: Set<string>, b: Set<string>): number {
  if (a.size === 0 && b.size === 0) return 0;
  let intersection = 0;
  for (const word of a) {
    if (b.has(word)) intersection += 1;
  }
  const union = a.size + b.size - intersection;
  if (union === 0) return 0;
  return intersection / union;
}

export function isTopicRepeat(candidate: string, existing: string): boolean {
  const normCandidate = normalizeTopic(candidate);
  const normExisting = normalizeTopic(existing);
  if (!normCandidate || !normExisting) return false;
  if (normCandidate === normExisting) return true;
  const similarity = jaccardSimilarity(topicWordSet(normCandidate), topicWordSet(normExisting));
  return similarity >= REPEAT_JACCARD_THRESHOLD;
}
