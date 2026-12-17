import { API_BASE_URL } from "../utils/constants.js";

async function handleResponse(res) {
  let body;
  try {
    body = await res.json();
  } catch {
    body = null;
  }
  if (!res.ok) {
    const message = body?.message || `Request failed with status ${res.status}`;
    throw new Error(message);
  }
  return body;
}

export async function checkHealth() {
  const res = await fetch(`${API_BASE_URL}/api/health`);
  return handleResponse(res);
}

export async function fetchTaxonomy() {
  const res = await fetch(`${API_BASE_URL}/api/taxonomy`);
  return handleResponse(res);
}

/**
 * Full pipeline: upload -> segment -> extract crops -> embed -> retrieve.
 * @param {File} imageFile
 * @param {{ topK?: number, maxItems?: number }} options
 */
export async function analyzeImage(imageFile, options = {}) {
  const formData = new FormData();
  formData.append("image", imageFile);
  if (options.topK) formData.append("top_k", String(options.topK));
  if (options.maxItems) formData.append("max_items", String(options.maxItems));

  const res = await fetch(`${API_BASE_URL}/api/analyze`, {
    method: "POST",
    body: formData,
  });
  return handleResponse(res);
}

/**
 * Re-run similarity search for a single previously-segmented crop, e.g.
 * with a different top_k or category filter than /api/analyze used.
 * @param {string} cropId
 * @param {{ topK?: number, category?: string }} options
 */
export async function retrieveSimilar(cropId, options = {}) {
  const res = await fetch(`${API_BASE_URL}/api/retrieve`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      crop_id: cropId,
      top_k: options.topK,
      category: options.category,
    }),
  });
  return handleResponse(res);
}

/** Search directly with a standalone garment photo (no segmentation). */
export async function searchImage(imageFile, options = {}) {
  const formData = new FormData();
  formData.append("image", imageFile);
  if (options.topK) formData.append("top_k", String(options.topK));
  if (options.category) formData.append("category", options.category);

  const res = await fetch(`${API_BASE_URL}/api/search`, {
    method: "POST",
    body: formData,
  });
  return handleResponse(res);
}
