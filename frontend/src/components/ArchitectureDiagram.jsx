import { useState } from "react";

const STAGES = [
  {
    id: "input",
    step: "01",
    title: "Input Acquisition",
    model: "RGB Tensor (512×512)",
    desc: "Arbitrary user or catalog photos resized and ImageNet-normalized (μ=[0.485, 0.456, 0.406], σ=[0.229, 0.224, 0.225]).",
    badge: "Preprocessing",
    detail: "Maintains aspect ratio and canonical dimension for MiT multi-scale patch extraction.",
  },
  {
    id: "segformer",
    step: "02",
    title: "SegFormer-B2 Segmentation",
    model: "MiT-B2 Transformer + MLP Decoder",
    desc: "Hierarchical transformer captures fine details and global context without positional bias; outputs 47-class probability maps.",
    badge: "Cross-Entropy + Dice Loss",
    detail: "Trained with λ_CE + 1.0·λ_Dice across iMaterialist FGVC7 with mixed-precision fp16.",
  },
  {
    id: "extraction",
    step: "03",
    title: "Garment Crop Extraction",
    model: "Connected Components & BBox Masking",
    desc: "Isolates distinct garments, collars, lapels, sleeves, and trousers into high-resolution isolated masked crops.",
    badge: "Morphological Filtering",
    detail: "Filters spurious noise (pixel_area > 150) and extracts tight bounding boxes.",
  },
  {
    id: "dinov2",
    step: "04",
    title: "DINOv2 ViT-S/14 Embedding",
    model: "Self-Supervised Vision Transformer",
    desc: "Frozen DINOv2 model encodes garment crops at 224×224 resolution into rich, style-sensitive 384-dimensional latent vectors.",
    badge: "L2-Normalized (||v||₂ = 1)",
    detail: "Eliminates class bias; captures lapel cut, cloth texture, pattern, and silhouette.",
  },
  {
    id: "faiss",
    step: "05",
    title: "FAISS Nearest Neighbor Index",
    model: "IndexFlatIP Exact Inner-Product",
    desc: "Performs exact inner product similarity search over 273,416 pre-embedded catalog items with sub-millisecond throughput.",
    badge: "Exact Cosine Metric",
    detail: "Inner product on L2-normalized vectors is mathematically identical to cosine similarity: S(q, c) = q · c.",
  },
  {
    id: "ranking",
    step: "06",
    title: "Class-Aware Ranking",
    model: "Category-Constrained Filtering",
    desc: "Ensures retrieved items strictly match the query's detected apparel category (e.g., query jacket matches catalog jackets).",
    badge: "Top-K Selection",
    detail: "Allows interactive top-5, 10, or 20 retrieval with confidence scores and catalog references.",
  },
];

export default function ArchitectureDiagram() {
  const [activeStage, setActiveStage] = useState(STAGES[1]);

  return (
    <section className="conf-section" id="architecture">
      <div className="section-header">
        <span className="section-eyebrow">METHODOLOGY &amp; SYSTEM DESIGN</span>
        <h2 className="section-title">End-to-End Pipeline Architecture</h2>
        <p className="section-desc">
          Dual-stage computer vision framework coupling hierarchical transformer semantic segmentation
          with self-supervised metric learning and fast vector similarity indexing.
        </p>
      </div>

      <div className="arch-flow">
        {STAGES.map((stage) => {
          const isSelected = activeStage.id === stage.id;
          return (
            <div
              key={stage.id}
              className={`arch-flow__step ${isSelected ? "arch-flow__step--selected" : ""}`}
              onClick={() => setActiveStage(stage)}
            >
              <div className="step-num">{stage.step}</div>
              <div className="step-body">
                <span className="step-tag">{stage.badge}</span>
                <h4 className="step-title">{stage.title}</h4>
                <p className="step-model">{stage.model}</p>
              </div>
            </div>
          );
        })}
      </div>

      <div className="arch-detail-card">
        <div className="arch-detail-card__header">
          <span className="badge badge--primary">Stage {activeStage.step}: {activeStage.badge}</span>
          <h3 className="arch-detail-card__title">{activeStage.title} — <code>{activeStage.model}</code></h3>
        </div>
        <p className="arch-detail-card__text">{activeStage.desc}</p>
        <div className="arch-detail-card__callout">
          <strong>Implementation Note:</strong> {activeStage.detail}
        </div>
      </div>
    </section>
  );
}

