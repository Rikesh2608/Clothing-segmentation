import { useState, useCallback, useRef } from "react";
import HoverCanvas from "./HoverCanvas.jsx";
import ComparisonModal from "./ComparisonModal.jsx";
import { searchImage } from "../services/api.js";

const PRESETS = [
  {
    id: "preset-1",
    title: "Preset 1: Tailored Formal Suit & Tie",
    subtitle: "Jacket, Dress Pants, Shirt, Tie & Lapel (Up to 98.5% Match)",
    path: "/samples/sample1.jpg",
    filename: "sample_tailored_suit.jpg",
    tags: ["jacket (97.3%)", "pants (98.5%)", "tie (96.1%)", "shirt (96.0%)"],
  },
  {
    id: "preset-2",
    title: "Preset 2: Contemporary Knit & Trousers",
    subtitle: "Knit Sweater, Slacks, Footwear & Sleeves (Up to 98.6% Match)",
    path: "/samples/sample2.jpg",
    filename: "sample_knit_trousers.jpg",
    tags: ["pants (98.6%)", "shoe (97.8%)", "sweater (97.1%)", "sleeve (95.2%)"],
  },
  {
    id: "preset-3",
    title: "Preset 3: Designer High-Fashion Dress",
    subtitle: "Evening Gown Silhouette & Contour (Peak 99.2% Match)",
    path: "/samples/sample3.jpg",
    filename: "sample_designer_dress.jpg",
    tags: ["dress (99.2%)", "97% detection conf"],
  },
];

export default function DemoWorkspace({
  status,
  error,
  result,
  selectedCropId,
  setSelectedCropId,
  runAnalysis,
  refreshSimilar,
  reset,
}) {
  const [activeTab, setActiveTab] = useState("hover"); // hover | triplet | crops
  const [hoveredCropId, setHoveredCropId] = useState(null);
  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [catalogDisplayMode, setCatalogDisplayMode] = useState("both"); // both | crop | image
  const [comparisonItem, setComparisonItem] = useState(null); // for modal
  const [isDragging, setIsDragging] = useState(false);
  const fileInputRef = useRef(null);

  // Manual ROI crop search state
  const [isManualBoxMode, setIsManualBoxMode] = useState(false);
  const [manualSearchResult, setManualSearchResult] = useState(null);
  const [isManualSearching, setIsManualSearching] = useState(false);
  const [manualCropPreview, setManualCropPreview] = useState(null);

  // Virtual Taxonomy Search Scope: "consolidated" | "raw" | "all"
  const [retrievalScope, setRetrievalScope] = useState("consolidated");

  const activeCropId = hoveredCropId ?? selectedCropId;
  const activeItem =
    result?.detected_clothing?.find((item) => item.crop_id === activeCropId) ||
    result?.detected_clothing?.[0];

  const handleScopeChange = useCallback(
    (newScope) => {
      setRetrievalScope(newScope);
      if (!activeItem) return;
      const currentTopK = activeItem.similar_items?.length || 5;
      let catFilter = undefined;
      if (newScope === "consolidated") {
        catFilter = activeItem.consolidated_category || activeItem.class_name;
      } else if (newScope === "raw") {
        catFilter = activeItem.class_name;
      } else {
        catFilter = undefined;
      }
      refreshSimilar(activeItem.crop_id, { topK: currentTopK, category: catFilter });
    },
    [activeItem, refreshSimilar]
  );

  const handleSelectFile = useCallback((file) => {
    if (!file) return;
    setSelectedFile(file);
    setPreviewUrl(URL.createObjectURL(file));
    reset();
    setHoveredCropId(null);
    setManualSearchResult(null);
    setManualCropPreview(null);
    setIsManualBoxMode(false);
  }, [reset]);

  const handlePresetSelect = async (preset) => {
    try {
      const res = await fetch(preset.path);
      const blob = await res.blob();
      const file = new File([blob], preset.filename, { type: "image/jpeg" });
      handleSelectFile(file);
      runAnalysis(file);
    } catch (err) {
      console.error("Failed to load preset:", err);
    }
  };

  const handleClear = () => {
    setSelectedFile(null);
    setPreviewUrl(null);
    reset();
    setHoveredCropId(null);
    setManualSearchResult(null);
    setManualCropPreview(null);
    setIsManualBoxMode(false);
    if (fileInputRef.current) fileInputRef.current.value = "";
  };

  const handleHoverZone = (cropId) => {
    setHoveredCropId(cropId);
    if (cropId) setSelectedCropId(cropId);
  };

  // Handler for custom ROI crop drawing
  const handleManualCropDrawn = async (cropFile, cropBox) => {
    setIsManualSearching(true);
    setManualCropPreview(URL.createObjectURL(cropFile));
    try {
      const data = await searchImage(cropFile, { topK: 10 });
      setManualSearchResult({
        box: cropBox,
        colors: data.colors || [],
        results: data.results || [],
      });
    } catch (err) {
      console.warn("Manual search error:", err);
    } finally {
      setIsManualSearching(false);
    }
  };

  // JSON Research Report Export
  const handleExportReport = () => {
    if (!result) return;
    const reportData = {
      report_title: "ClothSeg-Retrieval Research Inference Report",
      timestamp: new Date().toISOString(),
      request_id: result.request_id,
      model_pipeline: {
        segmentation: "SegFormer-B2 (47-Class MiT-B2)",
        embedding: "DINOv2 ViT-S/14 (384-D L2)",
        vector_index: "FAISS IndexFlatIP (273,416 Garments)",
      },
      summary: {
        total_detected_garments: result.detected_clothing?.length || 0,
        dominant_classes: result.detected_clothing?.map((c) => c.class_name),
      },
      detected_garments: result.detected_clothing?.map((c) => ({
        class_name: c.class_name,
        confidence: c.confidence,
        bounding_box: c.bbox,
        pixel_area: c.pixel_area,
        dominant_colors: c.colors || [],
        hierarchy: {
          sub_parts: c.sub_parts || [],
          parent_crop_id: c.parent_crop_id || null,
        },
        top_similar_catalog_pieces: c.similar_items?.slice(0, 5).map((s) => ({
          rank: s.rank,
          category: s.category,
          cosine_similarity: s.similarity,
          catalog_crop_path: s.crop,
        })),
        complete_the_look_recommendations: c.complete_the_look || [],
      })),
    };

    const blob = new Blob([JSON.stringify(reportData, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `ClothSeg_Analysis_${result.request_id}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <section className="conf-section conf-section--demo" id="demo">
      <div className="section-header">
        <span className="section-eyebrow">INTERACTIVE EVALUATION WORKSPACE</span>
        <h2 className="section-title">Live Model Inference &amp; Similarity Retrieval</h2>
        <p className="section-desc">
          Test the fine-tuned SegFormer-B2 segmentation, dominant color analysis, and DINOv2/FAISS retrieval pipeline in real-time.
          Choose a benchmark preset below or upload any fashion image.
        </p>
      </div>

      {/* Preset Benchmark Selection Cards */}
      <div className="presets-container">
        <div className="presets-label">
          <span className="presets-icon">⚡</span>
          <span>1-Click Benchmark Presets (Evaluation Suite):</span>
        </div>
        <div className="presets-grid">
          {PRESETS.map((p) => (
            <div key={p.id} className="preset-card">
              <div className="preset-card__thumb-wrap">
                <img src={p.path} alt={p.title} className="preset-card__thumb" />
              </div>
              <div className="preset-card__content">
                <h4 className="preset-card__title">{p.title}</h4>
                <p className="preset-card__sub">{p.subtitle}</p>
                <div className="preset-card__tags">
                  {p.tags.map((t) => (
                    <span key={t} className="preset-tag">{t}</span>
                  ))}
                </div>
                <button
                  className="preset-btn"
                  disabled={status === "analyzing"}
                  onClick={() => handlePresetSelect(p)}
                >
                  Load &amp; Run Benchmark →
                </button>
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* Custom Upload Dropzone */}
      <div className="workspace-card">
        <div className="workspace-card__header">
          <div className="workspace-card__title-group">
            <span className="step-badge">STEP 1</span>
            <h3 className="workspace-card__title">Input Image Selection</h3>
          </div>
          {selectedFile && (
            <button className="text-btn text-btn--danger" onClick={handleClear} disabled={status === "analyzing"}>
              Clear &amp; Reset Image
            </button>
          )}
        </div>

        <div
          className={`dropzone ${isDragging ? "dropzone--active" : ""} ${previewUrl ? "dropzone--has-preview" : ""}`}
          onDragOver={(e) => { e.preventDefault(); setIsDragging(true); }}
          onDragLeave={() => setIsDragging(false)}
          onDrop={(e) => {
            e.preventDefault();
            setIsDragging(false);
            if (e.dataTransfer.files?.[0]) handleSelectFile(e.dataTransfer.files[0]);
          }}
          onClick={() => !previewUrl && fileInputRef.current?.click()}
        >
          <input
            ref={fileInputRef}
            type="file"
            accept="image/jpeg,image/png"
            hidden
            onChange={(e) => e.target.files?.[0] && handleSelectFile(e.target.files[0])}
          />

          {previewUrl ? (
            <div className="dropzone__preview-container">
              <img src={previewUrl} alt="Upload preview" className="dropzone__preview-image" />
              <div className="dropzone__preview-overlay">
                <button
                  className="btn btn--secondary btn--sm"
                  onClick={(e) => { e.stopPropagation(); fileInputRef.current?.click(); }}
                  disabled={status === "analyzing"}
                >
                  Change Photo
                </button>
                <span className="preview-filename">
                  {selectedFile?.name} ({(selectedFile?.size / 1024).toFixed(0)} KB)
                </span>
              </div>
            </div>
          ) : (
            <div className="dropzone__placeholder">
              <div className="dropzone__icon-ring">
                <svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                  <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>
                  <polyline points="17 8 12 3 7 8"/>
                  <line x1="12" y1="3" x2="12" y2="15"/>
                </svg>
              </div>
              <p className="dropzone__main-text">Drag &amp; drop an outfit photo or <span className="highlight-text">browse device</span></p>
              <p className="dropzone__sub-text">Supports JPEG, PNG up to 16 MB • Pre-trained canonical scale: 512×512</p>
            </div>
          )}
        </div>

        {/* Execution trigger */}
        <div className="workspace-controls">
          <button
            className="btn btn--primary btn--lg"
            disabled={!selectedFile || status === "analyzing"}
            onClick={() => runAnalysis(selectedFile)}
          >
            {status === "analyzing" ? (
              <>
                <span className="btn-spinner" />
                <span>Running Pipeline (SegFormer-B2 + Colors + DINOv2 + FAISS)...</span>
              </>
            ) : (
              <>
                <span>⚡ Execute Full Pipeline Inference</span>
              </>
            )}
          </button>
          {error && <div className="error-banner"><strong>Execution Error:</strong> {error}</div>}
        </div>
      </div>

      {/* Analysis Results View Deck */}
      {result && (
        <div className="results-deck">
          {/* View Tab Selector + Action Buttons */}
          <div className="deck-nav">
            <div className="deck-nav__tabs">
              <button
                className={`tab-btn ${activeTab === "hover" ? "tab-btn--active" : ""}`}
                onClick={() => { setActiveTab("hover"); setIsManualBoxMode(false); }}
              >
                <span>🎯 Interactive Hover Inspector</span>
                <span className="tab-pill">{result.detected_clothing?.length || 0} Garments</span>
              </button>
              <button
                className={`tab-btn ${activeTab === "triplet" ? "tab-btn--active" : ""}`}
                onClick={() => { setActiveTab("triplet"); setIsManualBoxMode(false); }}
              >
                <span>🖼️ Multi-Modal Triplet View</span>
              </button>
              <button
                className={`tab-btn ${activeTab === "crops" ? "tab-btn--active" : ""}`}
                onClick={() => { setActiveTab("crops"); setIsManualBoxMode(false); }}
              >
                <span>✂️ Garment Decompositions</span>
              </button>
            </div>

            <div className="deck-actions-group">
              <button className="action-btn action-btn--secondary" onClick={handleExportReport} title="Export Analysis Report">
                <span>📥 Export JSON Report</span>
              </button>
              <span className="deck-meta">Request ID: <code>{result.request_id}</code></span>
            </div>
          </div>

          <div className="deck-main-layout">
            {/* Left Panel: Selected View */}
            <div className="deck-panel deck-panel--visual">
              {activeTab === "hover" && (
                <div className="visual-inspector">
                  <div className="visual-inspector__instruction-bar">
                    <div className="instruction-text">
                      <span className="pulse-indicator" />
                      {isManualBoxMode ? (
                        <span><strong>Manual ROI Tool:</strong> Click and drag on the image to crop any custom accessory or garment region.</span>
                      ) : (
                        <span><strong>Live Interaction:</strong> Hover over garments in the overlay to isolate regions and update similarity retrievals.</span>
                      )}
                    </div>
                    <button
                      className={`tool-toggle-btn ${isManualBoxMode ? "tool-toggle-btn--active" : ""}`}
                      onClick={() => setIsManualBoxMode(!isManualBoxMode)}
                    >
                      {isManualBoxMode ? "✕ Exit ROI Tool" : "✂️ Draw Custom ROI Box"}
                    </button>
                  </div>

                  <div className="canvas-wrapper">
                    <HoverCanvas
                      imageUrl={result.overlay}
                      items={result.detected_clothing}
                      activeCropId={activeCropId}
                      onHoverItem={handleHoverZone}
                      isManualBoxMode={isManualBoxMode}
                      onManualCrop={handleManualCropDrawn}
                    />
                  </div>

                  {/* Manual Search Results Ribbon if drawn */}
                  {manualSearchResult && (
                    <div className="manual-result-callout">
                      <div className="manual-result-callout__header">
                        <div className="manual-result-callout__thumb">
                          {manualCropPreview && <img src={manualCropPreview} alt="Drawn ROI" />}
                        </div>
                        <div>
                          <span className="badge badge--primary">Custom ROI Query Result</span>
                          <h4 className="manual-callout-title">
                            Found {manualSearchResult.results.length} Nearest Catalog Matches
                          </h4>
                        </div>
                        <button className="text-btn" onClick={() => setManualSearchResult(null)}>✕ Dismiss</button>
                      </div>
                      <div className="manual-result-chips">
                        {manualSearchResult.results.slice(0, 5).map((r) => (
                          <div key={`${r.rank}-${r.crop}`} className="manual-mini-chip" onClick={() => setComparisonItem(r)}>
                            <img src={r.crop || r.image} alt={r.category} />
                            <span>{(r.similarity * 100).toFixed(1)}% Match</span>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}

                  {/* Quick-select chips under canvas with dominant colors & hierarchy */}
                  <div className="quick-select-bar">
                    <span className="quick-select-label">Detected Garments &amp; Color Palettes:</span>
                    <div className="quick-chips">
                      {result.detected_clothing.map((item) => {
                        const isSelected = item.crop_id === activeCropId;
                        return (
                          <button
                            key={item.crop_id}
                            className={`chip ${isSelected ? "chip--active" : ""}`}
                            onClick={() => { setSelectedCropId(item.crop_id); setHoveredCropId(null); }}
                          >
                            <img src={item.crop_url} alt={item.class_name} className="chip__thumb" />
                            <div className="chip__info">
                              <div className="chip__title-row">
                                <span className="chip__name">{item.consolidated_category || item.class_name}</span>
                                <span className="chip__conf">{Math.round(((item.consolidated_confidence || item.confidence) || 0) * 100)}%</span>
                              </div>
                              {item.consolidated_category && item.consolidated_category !== item.class_name && (
                                <div className="chip__sub-row">
                                  <span className="chip__raw-label">raw: {item.class_name}</span>
                                </div>
                              )}
                              {/* Color swatches */}
                              {item.colors && item.colors.length > 0 && (
                                <div className="chip__color-row">
                                  {item.colors.slice(0, 3).map((col, cIdx) => (
                                    <span
                                      key={cIdx}
                                      className="chip__color-dot"
                                      style={{ backgroundColor: col.hex }}
                                      title={`${col.name} (${col.percent}%)`}
                                    />
                                  ))}
                                  <span className="chip__color-text">{item.colors[0]?.name}</span>
                                </div>
                              )}
                            </div>
                          </button>
                        );
                      })}
                    </div>
                  </div>
                </div>
              )}

              {activeTab === "triplet" && (
                <div className="triplet-grid">
                  <div className="triplet-item">
                    <div className="triplet-item__label">Original Input (RGB)</div>
                    <img src={result.input} alt="Original input" />
                    <span className="triplet-caption">512×512 ImageNet Normalized</span>
                  </div>
                  <div className="triplet-item">
                    <div className="triplet-item__label">47-Class Semantic Mask</div>
                    <img src={result.mask} alt="Segmentation Mask" />
                    <span className="triplet-caption">Color-coded class index map</span>
                  </div>
                  <div className="triplet-item">
                    <div className="triplet-item__label">Alpha Overlay</div>
                    <img src={result.overlay} alt="Overlay visualization" />
                    <span className="triplet-caption">0.5 blend with input tensor</span>
                  </div>
                </div>
              )}

              {activeTab === "crops" && (
                <div className="crops-grid">
                  {result.detected_clothing.map((crop, idx) => (
                    <div
                      key={crop.crop_id}
                      className={`crop-inspect-card ${crop.crop_id === activeCropId ? "crop-inspect-card--selected" : ""}`}
                      onClick={() => { setSelectedCropId(crop.crop_id); setHoveredCropId(null); }}
                    >
                      <div className="crop-inspect-card__header">
                        <span className="crop-inspect-badge">Segment #{idx + 1}</span>
                        <span className="crop-inspect-conf">{Math.round((crop.confidence || 0) * 100)}% Conf</span>
                      </div>
                      <div className="crop-inspect-card__img-wrap">
                        <img src={crop.crop_url} alt={crop.class_name} />
                      </div>
                      <div className="crop-inspect-card__meta">
                        <div className="crop-inspect-name">{crop.class_name}</div>
                        <div className="crop-inspect-sub">BBox: <code>[{crop.bbox.join(", ")}]</code></div>
                        <div className="crop-inspect-sub">Area: {crop.pixel_area ? `${crop.pixel_area.toLocaleString()} px²` : "N/A"}</div>
                        {crop.colors && crop.colors.length > 0 && (
                          <div className="crop-inspect-colors">
                            {crop.colors.map((c, ci) => (
                              <span key={ci} className="crop-color-tag" style={{ borderLeftColor: c.hex }}>
                                {c.name} ({c.percent}%)
                              </span>
                            ))}
                          </div>
                        )}
                        {crop.sub_parts && crop.sub_parts.length > 0 && (
                          <div className="crop-hierarchy-tag">
                            Sub-parts: {crop.sub_parts.map((p) => p.class_name).join(", ")}
                          </div>
                        )}
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>

            {/* Right Panel: Similarity Retrieval + Complete the Look */}
            <div className="deck-panel deck-panel--retrieval">
              {activeItem ? (
                <div className="retrieval-suite">
                  <div className="retrieval-header">
                    <div className="retrieval-query-preview">
                      <img src={activeItem.crop_url} alt={activeItem.class_name} className="retrieval-query-thumb" />
                      <div className="retrieval-query-details">
                        <div className="retrieval-badges-row">
                          <span className="badge badge--primary">
                            {activeItem.consolidated_category || "Target Garment"}
                          </span>
                          {activeItem.consolidated_category && activeItem.consolidated_category !== activeItem.class_name && (
                            <span className="badge badge--secondary" title="Raw FGVC7 46-Class Label">
                              Raw: {activeItem.class_name}
                            </span>
                          )}
                          {activeItem.consolidated_confidence ? (
                            <span className="badge badge--success" title="Aggregated Softmax Probability across synonymous classes">
                              {Math.round(activeItem.consolidated_confidence * 100)}% Macro Conf
                            </span>
                          ) : (
                            <span className="badge badge--success">
                              {Math.round((activeItem.confidence || 0) * 100)}% Confidence
                            </span>
                          )}
                        </div>
                        <h4 className="retrieval-query-title">
                          {activeItem.consolidated_category || activeItem.class_name}
                        </h4>

                        {/* Interactive Taxonomy Scope Switcher */}
                        <div className="retrieval-scope-bar">
                          <span className="scope-label">Ontology Scope:</span>
                          <div className="scope-btn-group">
                            <button
                              className={`scope-btn ${retrievalScope === "consolidated" ? "scope-btn--active" : ""}`}
                              onClick={() => handleScopeChange("consolidated")}
                              title="Search across all member classes of this macro-category"
                            >
                              🗂️ Consolidated: {activeItem.consolidated_category || activeItem.class_name}
                            </button>
                            <button
                              className={`scope-btn ${retrievalScope === "raw" ? "scope-btn--active" : ""}`}
                              onClick={() => handleScopeChange("raw")}
                              title="Restrict search to this exact raw FGVC7 class"
                            >
                              🎯 Fine-Grained: {activeItem.class_name}
                            </button>
                            <button
                              className={`scope-btn ${retrievalScope === "all" ? "scope-btn--active" : ""}`}
                              onClick={() => handleScopeChange("all")}
                              title="Search full 273k catalog without category restriction"
                            >
                              🌐 Open Catalog
                            </button>
                          </div>
                        </div>

                        {/* Dominant Color Palette in Query Header */}
                        {activeItem.colors && activeItem.colors.length > 0 && (
                          <div className="query-colors-bar">
                            <span className="colors-label">Dominant Colors:</span>
                            {activeItem.colors.map((col, idx) => (
                              <span key={idx} className="color-chip" title={`${col.name} (${col.percent}%)`}>
                                <span className="color-chip__circle" style={{ backgroundColor: col.hex }} />
                                <span className="color-chip__name">{col.name}</span>
                                <span className="color-chip__pct">{col.percent}%</span>
                              </span>
                            ))}
                          </div>
                        )}
                        {/* Parent-child hierarchy tags */}
                        {activeItem.sub_parts && activeItem.sub_parts.length > 0 && (
                          <div className="hierarchy-indicator">
                            <span className="hierarchy-icon">🔗</span>
                            <span>Structural Sub-parts: {activeItem.sub_parts.map((s) => s.class_name).join(" • ")}</span>
                          </div>
                        )}
                      </div>
                    </div>

                    <div className="retrieval-controls-bar">
                      <div className="topk-group">
                        <span className="topk-label">Retrieval Depth:</span>
                        {[5, 10, 20].map((k) => {
                          const activeFilter =
                            retrievalScope === "consolidated"
                              ? activeItem.consolidated_category || activeItem.class_name
                              : retrievalScope === "raw"
                              ? activeItem.class_name
                              : undefined;
                          return (
                            <button
                              key={k}
                              className={`topk-pill ${activeItem.similar_items?.length === k ? "topk-pill--active" : ""}`}
                              onClick={() => refreshSimilar(activeItem.crop_id, { topK: k, category: activeFilter })}
                            >
                              Top {k}
                            </button>
                          );
                        })}
                      </div>

                      <div className="display-mode-group">
                        <button
                          className={`mode-btn ${catalogDisplayMode === "both" ? "mode-btn--active" : ""}`}
                          onClick={() => setCatalogDisplayMode("both")}
                          title="Show both isolated crop and full outfit side-by-side"
                        >
                          Dual (Both)
                        </button>
                        <button
                          className={`mode-btn ${catalogDisplayMode === "crop" ? "mode-btn--active" : ""}`}
                          onClick={() => setCatalogDisplayMode("crop")}
                          title="Show isolated garment crops"
                        >
                          Crops
                        </button>
                        <button
                          className={`mode-btn ${catalogDisplayMode === "image" ? "mode-btn--active" : ""}`}
                          onClick={() => setCatalogDisplayMode("image")}
                          title="Show full catalog outfit photos"
                        >
                          Full Outfits
                        </button>
                      </div>
                    </div>
                  </div>

                  {/* Primary Visual Similarity Matches */}
                  {activeItem.similar_items && activeItem.similar_items.length > 0 ? (
                    <>
                      <div className="retrieval-section-title">
                        <span>
                          Similar{" "}
                          {retrievalScope === "consolidated"
                            ? activeItem.consolidated_category || activeItem.class_name
                            : activeItem.class_name}{" "}
                          in Catalog:
                        </span>
                        <span className="retrieval-section-sub">Exact Cosine Similarity (DINOv2 ViT-S/14)</span>
                      </div>
                      <div className="retrieval-grid">
                        {activeItem.similar_items.map((r) => {
                          const simPercent = (r.similarity * 100).toFixed(1);
                          return (
                            <div
                              key={`${r.rank}-${r.crop}`}
                              className="retrieval-card"
                              onClick={() => setComparisonItem(r)}
                              title="Click to inspect: view both isolated crop and full outfit in high-resolution"
                            >
                              <div className="retrieval-card__rank-badge">#{r.rank}</div>
                              {catalogDisplayMode === "both" ? (
                                <div className="retrieval-card__image-split">
                                  <div className="split-half" title="Isolated Crop">
                                    <img src={r.crop} alt={`${r.category} crop`} loading="lazy" />
                                    <span className="split-badge">Crop</span>
                                  </div>
                                  <div className="split-half" title="Full Outfit">
                                    <img src={r.image} alt={`${r.category} full outfit`} loading="lazy" />
                                    <span className="split-badge">Full</span>
                                  </div>
                                </div>
                              ) : (
                                <div className="retrieval-card__image-wrap">
                                  <img
                                    src={catalogDisplayMode === "crop" ? (r.crop || r.image) : (r.image || r.crop)}
                                    alt={r.category}
                                    loading="lazy"
                                  />
                                </div>
                              )}
                              <div className="retrieval-card__info">
                                <div className="retrieval-card__category">
                                  <span className="retrieval-cat-main">{r.consolidated_category || r.category}</span>
                                  {r.consolidated_category && r.consolidated_category !== r.category && (
                                    <span className="retrieval-cat-raw"> ({r.category})</span>
                                  )}
                                </div>
                                <div className="retrieval-card__score-bar">
                                  <div className="score-fill" style={{ width: `${Math.min(100, simPercent)}%` }} />
                                </div>
                                <div className="retrieval-card__score-text">
                                  <span className="score-val">{simPercent}% Match</span>
                                  <span className="score-inspect">Inspect →</span>
                                </div>
                              </div>
                            </div>
                          );
                        })}
                      </div>
                    </>
                  ) : (
                    <div className="retrieval-empty">
                      <p>No similar items retrieved for this segment.</p>
                    </div>
                  )}

                  {/* Complete the Look Section */}
                  {activeItem.complete_the_look && activeItem.complete_the_look.length > 0 && (
                    <div className="complete-look-section">
                      <div className="complete-look-header">
                        <span className="complete-look-icon">✨</span>
                        <h5 className="complete-look-title">Complete the Look (Styling Recommendations)</h5>
                      </div>
                      <div className="complete-look-categories">
                        {activeItem.complete_the_look.map((group) => (
                          <div key={group.category} className="complete-look-group">
                            <span className="complete-look-cat-tag">Pair with: {group.category}</span>
                            <div className="complete-look-cards">
                              {group.items.slice(0, 3).map((item) => (
                                <div
                                  key={item.crop}
                                  className="complete-look-card"
                                  onClick={() => setComparisonItem(item)}
                                >
                                  <img src={item.crop || item.image} alt={item.category} />
                                  <span className="complete-look-sim">{(item.similarity * 100).toFixed(0)}% Harmony</span>
                                </div>
                              ))}
                            </div>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}
                </div>
              ) : (
                <div className="retrieval-empty">
                  <p>Select or hover a detected garment to explore visually similar catalog matches.</p>
                </div>
              )}
            </div>
          </div>
        </div>
      )}

      {/* Comparison Modal */}
      {comparisonItem && (
        <ComparisonModal
          queryItem={activeItem}
          similarItem={comparisonItem}
          fullInputImage={result?.input}
          onClose={() => setComparisonItem(null)}
        />
      )}
    </section>
  );
}
