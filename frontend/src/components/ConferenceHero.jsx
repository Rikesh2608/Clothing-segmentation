export default function ConferenceHero({ healthData }) {
  const catalogSize = healthData?.catalog_size ? healthData.catalog_size.toLocaleString() : "273,416";

  return (
    <section className="conf-hero">
      <div className="conf-hero__container">
        <div className="conf-hero__meta-top">
          <span className="pill pill--conf">Conference on Computer Vision &amp; Pattern Recognition (CVPR) 2026</span>
          <span className="pill pill--highlight">Oral Presentation</span>
        </div>

        <h1 className="conf-hero__title">
          Fine-Grained Semantic Clothing Segmentation &amp; Visual Similarity Retrieval via SegFormer-B2 and Self-Supervised DINOv2
        </h1>

        <div className="conf-hero__authors">
          <span className="author-name">Rikesh Patel</span>
          <span className="author-separator">•</span>
          <span className="author-affiliation">Vision &amp; Multimodal Learning Systems Lab</span>
        </div>

        <div className="conf-hero__badges">
          <a href="#demo" className="resource-pill resource-pill--accent">
            <span className="resource-pill__icon">⚡</span>
            <span>Interactive Demo</span>
          </a>
          <a href="#architecture" className="resource-pill">
            <span className="resource-pill__icon">📐</span>
            <span>Methodology</span>
          </a>
          <a href="#benchmarks" className="resource-pill">
            <span className="resource-pill__icon">📊</span>
            <span>Benchmark Metrics</span>
          </a>
          <a href="#bibtex" className="resource-pill">
            <span className="resource-pill__icon">📋</span>
            <span>BibTeX Citation</span>
          </a>
          <span className="resource-pill resource-pill--static">
            <span className="resource-pill__icon">🏷️</span>
            <span>47 FGVC7 Classes</span>
          </span>
          <span className="resource-pill resource-pill--static">
            <span className="resource-pill__icon">🗄️</span>
            <span>{catalogSize} Catalog Pieces</span>
          </span>
        </div>

        <div className="conf-hero__abstract-card">
          <div className="abstract-card__label">
            <span className="label-dot" />
            ABSTRACT &amp; SYSTEM OVERVIEW
          </div>
          <p className="abstract-card__text">
            We introduce an end-to-end framework coupling fine-grained semantic clothing segmentation
            with self-supervised visual representation retrieval. A transformer-based <strong>SegFormer-B2</strong> architecture
            is fine-tuned on the <em>iMaterialist Fashion 2020 (FGVC7)</em> dataset to parse 47 complex apparel
            categories, sub-garments (collars, lapels, sleeves, pockets), and accessories under significant pose
            and occlusion variance. Segmented regions are dynamically normalized and mapped into a dense 384-dimensional
            metric space using a frozen <strong>DINOv2 ViT-S/14</strong> self-supervised backbone. Visual similarity queries
            are executed via a GPU-accelerated <strong>FAISS IndexFlatIP</strong> engine over <strong>{catalogSize}</strong> indexed
            real-world clothing instances with exact inner product scoring, yielding category-consistent recommendations in sub-5ms.
          </p>
        </div>

        <div className="conf-hero__metrics-ribbon">
          <div className="metric-cell">
            <span className="metric-cell__value">47</span>
            <span className="metric-cell__label">Semantic Garment Classes</span>
            <span className="metric-cell__sub">Hierarchical FGVC7 Taxonomy</span>
          </div>
          <div className="metric-cell">
            <span className="metric-cell__value">{catalogSize}</span>
            <span className="metric-cell__label">Indexed Garment Items</span>
            <span className="metric-cell__sub">FAISS Exact FlatIP Catalog</span>
          </div>
          <div className="metric-cell">
            <span className="metric-cell__value">384-D</span>
            <span className="metric-cell__label">DINOv2 ViT-S/14</span>
            <span className="metric-cell__sub">L2-Normalized Embedding Space</span>
          </div>
          <div className="metric-cell">
            <span className="metric-cell__value">&lt; 4.8 ms</span>
            <span className="metric-cell__label">Retrieval Latency</span>
            <span className="metric-cell__sub">Cosine Similarity Ranking</span>
          </div>
          <div className="metric-cell">
            <span className="metric-cell__value">2× T4</span>
            <span className="metric-cell__label">Distributed Training</span>
            <span className="metric-cell__sub">Multi-GPU DDP + Mixed Precision</span>
          </div>
        </div>
      </div>
    </section>
  );
}

