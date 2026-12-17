import { useState, useEffect } from "react";

export default function ComparisonModal({
  queryItem,
  similarItem,
  fullInputImage,
  onClose,
}) {
  // viewMode: "both" (default: side-by-side crop & full outfit) | "crop" | "outfit"
  const [viewMode, setViewMode] = useState("both");
  const [lightboxImage, setLightboxImage] = useState(null);

  useEffect(() => {
    const handleKeyDown = (e) => {
      if (e.key === "Escape") {
        if (lightboxImage) {
          setLightboxImage(null);
        } else {
          onClose();
        }
      }
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [onClose, lightboxImage]);

  if (!queryItem || !similarItem) return null;

  const simPercent = (similarItem.similarity * 100).toFixed(1);
  const queryCrop = queryItem.crop_url;
  const queryFull = fullInputImage || queryItem.crop_url;

  const catalogCrop = similarItem.crop || similarItem.image;
  const catalogFull = similarItem.image || similarItem.crop;

  return (
    <div className="modal-backdrop" onClick={onClose} role="dialog" aria-modal="true">
      <div className="modal-card modal-card--spacious" onClick={(e) => e.stopPropagation()}>
        {/* Header */}
        <div className="modal-card__header">
          <div className="modal-card__title-group">
            <div className="modal-badges-wrap">
              <span className="badge badge--primary">Catalog Match #{similarItem.rank}</span>
              <span className="badge badge--success">{simPercent}% Cosine Match</span>
              <span className="badge badge--secondary">
                {similarItem.consolidated_category || similarItem.category}
              </span>
            </div>
            <h3 className="modal-card__title">
              Dual-View Inspector: Query Garment vs. Catalog Retrieval
            </h3>
          </div>
          <button className="icon-btn modal-close-btn" onClick={onClose} aria-label="Close modal">
            ✕
          </button>
        </div>

        {/* View Mode Controls: Dual View vs Crop Only vs Full Outfit */}
        <div className="modal-toolbar">
          <div className="modal-view-tabs">
            <button
              className={`modal-view-tab ${viewMode === "both" ? "modal-view-tab--active" : ""}`}
              onClick={() => setViewMode("both")}
            >
              👥 Dual View (Both Crop &amp; Full Outfit)
            </button>
            <button
              className={`modal-view-tab ${viewMode === "crop" ? "modal-view-tab--active" : ""}`}
              onClick={() => setViewMode("crop")}
            >
              ✂️ Only the Crop
            </button>
            <button
              className={`modal-view-tab ${viewMode === "outfit" ? "modal-view-tab--active" : ""}`}
              onClick={() => setViewMode("outfit")}
            >
              👗 Full Outfit Only
            </button>
          </div>
          <span className="modal-toolbar-hint">Click any photo to zoom in full resolution</span>
        </div>

        {/* Modal Body: Comparison Grid */}
        <div className="modal-card__body">
          <div className="comparison-grid comparison-grid--spacious">
            {/* Left Panel: Query Garment */}
            <div className="comparison-panel">
              <div className="comparison-panel__header">
                <div>
                  <span className="comparison-tag">Query Garment</span>
                  <div className="comparison-panel__title">
                    {queryItem.consolidated_category || queryItem.class_name}
                  </div>
                </div>
                <span className="comparison-meta">
                  Conf: {Math.round(((queryItem.consolidated_confidence || queryItem.confidence) || 0) * 100)}%
                </span>
              </div>

              {/* Dual View: Both Crop & Full Outfit */}
              {viewMode === "both" && (
                <div className="dual-preview-grid">
                  <div
                    className="preview-frame"
                    onClick={() => setLightboxImage({ src: queryCrop, title: "Query Isolated Crop", tag: "Crop" })}
                    title="Click to zoom Query Crop"
                  >
                    <div className="preview-frame__header">
                      <span className="preview-frame__badge preview-frame__badge--crop">✂️ Query Crop</span>
                      <span className="preview-frame__zoom-icon">🔍</span>
                    </div>
                    <div className="preview-frame__img-wrap">
                      <img src={queryCrop} alt="Query crop" />
                    </div>
                    <span className="preview-frame__hint">Click to zoom</span>
                  </div>

                  <div
                    className="preview-frame"
                    onClick={() => setLightboxImage({ src: queryFull, title: "Query Full Outfit", tag: "Full Outfit" })}
                    title="Click to zoom Query Full Outfit"
                  >
                    <div className="preview-frame__header">
                      <span className="preview-frame__badge preview-frame__badge--outfit">👗 Full Outfit</span>
                      <span className="preview-frame__zoom-icon">🔍</span>
                    </div>
                    <div className="preview-frame__img-wrap">
                      <img src={queryFull} alt="Query full outfit" />
                    </div>
                    <span className="preview-frame__hint">Click to zoom</span>
                  </div>
                </div>
              )}

              {/* Crop Only View */}
              {viewMode === "crop" && (
                <div
                  className="single-preview-frame"
                  onClick={() => setLightboxImage({ src: queryCrop, title: "Query Isolated Crop", tag: "Crop" })}
                >
                  <span className="preview-frame__badge preview-frame__badge--crop preview-frame__badge--floating">
                    ✂️ Query Isolated Crop
                  </span>
                  <img src={queryCrop} alt="Query isolated crop" />
                  <span className="preview-frame__hint">Click to zoom</span>
                </div>
              )}

              {/* Full Outfit Only View */}
              {viewMode === "outfit" && (
                <div
                  className="single-preview-frame"
                  onClick={() => setLightboxImage({ src: queryFull, title: "Query Full Outfit", tag: "Full Outfit" })}
                >
                  <span className="preview-frame__badge preview-frame__badge--outfit preview-frame__badge--floating">
                    👗 Query Full Outfit
                  </span>
                  <img src={queryFull} alt="Query full outfit" />
                  <span className="preview-frame__hint">Click to zoom</span>
                </div>
              )}

              {/* Details */}
              <div className="comparison-details">
                <div className="detail-row">
                  <span className="detail-label">Consolidated:</span>
                  <span className="detail-val">{queryItem.consolidated_category || "N/A"}</span>
                </div>
                <div className="detail-row">
                  <span className="detail-label">Fine-Grained Class:</span>
                  <span className="detail-val text-capitalize">{queryItem.class_name}</span>
                </div>
                {queryItem.bbox && (
                  <div className="detail-row">
                    <span className="detail-label">Bounding Box:</span>
                    <span className="detail-val"><code>[{queryItem.bbox.join(", ")}]</code></span>
                  </div>
                )}
                {queryItem.colors && queryItem.colors.length > 0 && (
                  <div className="detail-row">
                    <span className="detail-label">Dominant Colors:</span>
                    <span className="detail-val colors-pill-group">
                      {queryItem.colors.map((c, i) => (
                        <span key={i} className="mini-color-dot" style={{ backgroundColor: c.hex }} title={`${c.name} (${c.percent}%)`} />
                      ))}
                      <span className="color-text">{queryItem.colors[0]?.name}</span>
                    </span>
                  </div>
                )}
              </div>
            </div>

            {/* Center Similarity Meter */}
            <div className="comparison-divider">
              <div className="cosine-similarity-badge">
                <span className="cosine-label">Visual Similarity</span>
                <span className="cosine-score">{similarItem.similarity.toFixed(4)}</span>
                <span className="cosine-pct">{simPercent}% Match</span>
                <span className="cosine-bar-wrap">
                  <span className="cosine-bar-fill" style={{ width: `${Math.min(100, simPercent)}%` }} />
                </span>
                <span className="cosine-sub">DINOv2 ViT-S/14</span>
              </div>
            </div>

            {/* Right Panel: Catalog Retrieval Match */}
            <div className="comparison-panel">
              <div className="comparison-panel__header">
                <div>
                  <span className="comparison-tag comparison-tag--catalog">Retrieved Catalog Match</span>
                  <div className="comparison-panel__title">
                    {similarItem.consolidated_category || similarItem.category}
                  </div>
                </div>
                <span className="comparison-meta">Nearest Neighbor</span>
              </div>

              {/* Dual View: Both Crop & Full Outfit */}
              {viewMode === "both" && (
                <div className="dual-preview-grid">
                  <div
                    className="preview-frame"
                    onClick={() => setLightboxImage({ src: catalogCrop, title: "Catalog Isolated Crop", tag: "Catalog Crop" })}
                    title="Click to zoom Catalog Crop"
                  >
                    <div className="preview-frame__header">
                      <span className="preview-frame__badge preview-frame__badge--crop">✂️ Catalog Crop</span>
                      <span className="preview-frame__zoom-icon">🔍</span>
                    </div>
                    <div className="preview-frame__img-wrap">
                      <img src={catalogCrop} alt="Catalog crop" />
                    </div>
                    <span className="preview-frame__hint">Click to zoom</span>
                  </div>

                  <div
                    className="preview-frame"
                    onClick={() => setLightboxImage({ src: catalogFull, title: "Catalog Full Outfit", tag: "Full Outfit" })}
                    title="Click to zoom Catalog Full Outfit"
                  >
                    <div className="preview-frame__header">
                      <span className="preview-frame__badge preview-frame__badge--outfit">👗 Full Outfit</span>
                      <span className="preview-frame__zoom-icon">🔍</span>
                    </div>
                    <div className="preview-frame__img-wrap">
                      <img src={catalogFull} alt="Catalog full outfit" />
                    </div>
                    <span className="preview-frame__hint">Click to zoom</span>
                  </div>
                </div>
              )}

              {/* Crop Only View */}
              {viewMode === "crop" && (
                <div
                  className="single-preview-frame"
                  onClick={() => setLightboxImage({ src: catalogCrop, title: "Catalog Isolated Crop", tag: "Catalog Crop" })}
                >
                  <span className="preview-frame__badge preview-frame__badge--crop preview-frame__badge--floating">
                    ✂️ Catalog Isolated Crop
                  </span>
                  <img src={catalogCrop} alt="Catalog isolated crop" />
                  <span className="preview-frame__hint">Click to zoom</span>
                </div>
              )}

              {/* Full Outfit Only View */}
              {viewMode === "outfit" && (
                <div
                  className="single-preview-frame"
                  onClick={() => setLightboxImage({ src: catalogFull, title: "Catalog Full Outfit", tag: "Full Outfit" })}
                >
                  <span className="preview-frame__badge preview-frame__badge--outfit preview-frame__badge--floating">
                    👗 Catalog Full Outfit
                  </span>
                  <img src={catalogFull} alt="Catalog full outfit" />
                  <span className="preview-frame__hint">Click to zoom</span>
                </div>
              )}

              {/* Details */}
              <div className="comparison-details">
                <div className="detail-row">
                  <span className="detail-label">Consolidated:</span>
                  <span className="detail-val">{similarItem.consolidated_category || "N/A"}</span>
                </div>
                <div className="detail-row">
                  <span className="detail-label">Fine-Grained Class:</span>
                  <span className="detail-val text-capitalize">{similarItem.category}</span>
                </div>
                <div className="detail-row">
                  <span className="detail-label">Asset Links:</span>
                  <span className="detail-val asset-links">
                    <a href={catalogCrop} target="_blank" rel="noopener noreferrer" className="asset-link">
                      Open Crop ↗
                    </a>
                    {" • "}
                    <a href={catalogFull} target="_blank" rel="noopener noreferrer" className="asset-link">
                      Open Full Outfit ↗
                    </a>
                  </span>
                </div>
                <div className="detail-row">
                  <span className="detail-label">Index Metric:</span>
                  <span className="detail-val"><code>IndexFlatIP (Cosine)</code></span>
                </div>
              </div>
            </div>
          </div>
        </div>

        {/* Modal Footer */}
        <div className="modal-card__footer">
          <p className="modal-note">
            💡 Dual-view inspection displays both the isolated garment crop (the DINOv2 384-D latent vector source)
            and the complete original catalog outfit to evaluate context and styling alignment.
          </p>
          <div className="modal-footer-actions">
            <button className="btn btn--secondary" onClick={onClose}>
              Close Inspector
            </button>
          </div>
        </div>
      </div>

      {/* Fullscreen Lightbox Zoom Modal */}
      {lightboxImage && (
        <div
          className="lightbox-overlay"
          onClick={(e) => {
            e.stopPropagation();
            setLightboxImage(null);
          }}
        >
          <div className="lightbox-content" onClick={(e) => e.stopPropagation()}>
            <div className="lightbox-header">
              <span className="lightbox-title">{lightboxImage.title}</span>
              <span className="lightbox-tag">{lightboxImage.tag}</span>
              <button
                className="icon-btn lightbox-close-btn"
                onClick={() => setLightboxImage(null)}
              >
                ✕
              </button>
            </div>
            <div className="lightbox-img-wrap">
              <img src={lightboxImage.src} alt={lightboxImage.title} />
            </div>
            <div className="lightbox-footer">
              <span className="lightbox-hint">Press Esc or click anywhere outside to close</span>
              <a
                href={lightboxImage.src}
                target="_blank"
                rel="noopener noreferrer"
                className="btn btn--secondary btn--sm"
              >
                Open Full Asset in New Tab ↗
              </a>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
