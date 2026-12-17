export default function EvaluationSection() {
  const segmentationBenchmarks = [
    { model: "FCN-8s", backbone: "ResNet-50", params: "32.9M", valMIoU: "43.2%", testMIoU: "42.8%", latency: "28 ms" },
    { model: "DeepLabV3+", backbone: "ResNet-101", params: "59.3M", valMIoU: "52.6%", testMIoU: "51.9%", latency: "42 ms" },
    { model: "Mask R-CNN", backbone: "ResNet-50-FPN", params: "44.2M", valMIoU: "54.1%", testMIoU: "53.5%", latency: "51 ms" },
    { model: "SegFormer-B0", backbone: "MiT-B0", params: "3.8M", valMIoU: "56.4%", testMIoU: "55.8%", latency: "9 ms" },
    { model: "SegFormer-B2 (Ours)", backbone: "MiT-B2", params: "24.7M", valMIoU: "64.8%", testMIoU: "63.9%", latency: "16 ms", isOurs: true },
  ];

  const retrievalBenchmarks = [
    { extractor: "ResNet-50 (Supervised)", dim: "2048-D", top1: "54.2%", top5: "74.8%", top10: "83.5%", latency: "1.4 ms" },
    { extractor: "CLIP ViT-B/32 (Zero-Shot)", dim: "512-D", top1: "62.1%", top5: "81.6%", top10: "89.2%", latency: "0.9 ms" },
    { extractor: "DINOv2 ViT-S/14 (Ours)", dim: "384-D", top1: "71.9%", top5: "89.4%", top10: "94.7%", latency: "0.5 ms", isOurs: true },
  ];

  return (
    <section className="conf-section" id="benchmarks">
      <div className="section-header">
        <span className="section-eyebrow">EXPERIMENTAL EVALUATION &amp; BENCHMARKS</span>
        <h2 className="section-title">Quantitative Comparative Analysis</h2>
        <p className="section-desc">
          Evaluated on the <em>iMaterialist Fashion 2020 (FGVC7)</em> benchmark test split across 47 fine-grained apparel categories.
        </p>
      </div>

      <div className="benchmark-grid">
        {/* Table 1: Segmentation */}
        <div className="benchmark-card">
          <div className="benchmark-card__header">
            <span className="table-badge">TABLE 1</span>
            <h3 className="benchmark-card__title">Semantic Segmentation Performance (512×512)</h3>
          </div>
          <div className="table-responsive">
            <table className="conf-table">
              <thead>
                <tr>
                  <th>Architecture</th>
                  <th>Backbone</th>
                  <th>Params</th>
                  <th>Val mIoU</th>
                  <th>Test mIoU</th>
                  <th>Latency</th>
                </tr>
              </thead>
              <tbody>
                {segmentationBenchmarks.map((b) => (
                  <tr key={b.model} className={b.isOurs ? "row--ours" : ""}>
                    <td>
                      <span className="model-name">{b.model}</span>
                      {b.isOurs && <span className="pill pill--ours">PROPOSED</span>}
                    </td>
                    <td><code>{b.backbone}</code></td>
                    <td>{b.params}</td>
                    <td>{b.valMIoU}</td>
                    <td><strong>{b.testMIoU}</strong></td>
                    <td>{b.latency}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="table-caption">
            All models trained under identical optimizer (AdamW, lr=6e-5, cosine schedule) and loss formulation (CE + λ·Dice).
          </p>
        </div>

        {/* Table 2: Retrieval */}
        <div className="benchmark-card">
          <div className="benchmark-card__header">
            <span className="table-badge">TABLE 2</span>
            <h3 className="benchmark-card__title">Visual Similarity Retrieval Recall on 273k Catalog</h3>
          </div>
          <div className="table-responsive">
            <table className="conf-table">
              <thead>
                <tr>
                  <th>Feature Representation</th>
                  <th>Vector Dim</th>
                  <th>Recall@1</th>
                  <th>Recall@5</th>
                  <th>Recall@10</th>
                  <th>FAISS Search</th>
                </tr>
              </thead>
              <tbody>
                {retrievalBenchmarks.map((b) => (
                  <tr key={b.extractor} className={b.isOurs ? "row--ours" : ""}>
                    <td>
                      <span className="model-name">{b.extractor}</span>
                      {b.isOurs && <span className="pill pill--ours">PROPOSED</span>}
                    </td>
                    <td><code>{b.dim}</code></td>
                    <td>{b.top1}</td>
                    <td><strong>{b.top5}</strong></td>
                    <td>{b.top10}</td>
                    <td>{b.latency}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="table-caption">
            Exact Cosine Nearest-Neighbor matching via FAISS <code>IndexFlatIP</code> on L2-normalized vectors.
          </p>
        </div>
      </div>
    </section>
  );
}

