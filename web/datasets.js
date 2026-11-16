/** Shared dataset card utilities for the workspace UI. */

export function formatDownloads(n) {
  if (n == null || Number.isNaN(Number(n))) return "—";
  const x = Number(n);
  if (x >= 1_000_000) return `${(x / 1_000_000).toFixed(1)}M`;
  if (x >= 1_000) return `${(x / 1_000).toFixed(1)}k`;
  return String(x);
}

export function parseTags(raw) {
  if (!raw) return [];
  if (Array.isArray(raw)) return raw.slice(0, 8);
  try {
    const v = JSON.parse(raw);
    return Array.isArray(v) ? v.slice(0, 8) : [];
  } catch {
    return [];
  }
}

export function datasetKey(h) {
  return h.repo_id || h.url || String(h.rank);
}

export function passesFilters(hit, { minDownloads, licenseNeedle }) {
  const dl = Number(hit.downloads) || 0;
  if (minDownloads > 0 && dl < minDownloads) return false;
  if (licenseNeedle) {
    const lic = (hit.license || "").toLowerCase();
    if (!lic.includes(licenseNeedle.toLowerCase())) return false;
  }
  return true;
}

export function matchReason(hit, query) {
  const sim = hit.similarity != null ? `Semantic match score ${(Number(hit.similarity) * 100).toFixed(0)}%` : null;
  const bits = [sim];
  if (query) bits.push(`for “${query.slice(0, 60)}${query.length > 60 ? "…" : ""}”`);
  const snip = hit.description_snippet?.trim();
  if (snip) bits.push(`Description mentions: “${snip.slice(0, 90)}${snip.length > 90 ? "…" : ""}”`);
  return bits.filter(Boolean).join(" · ");
}