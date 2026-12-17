import { useState } from "react";

const BIBTEX = `@inproceedings{kanna2026clothseg,
  title     = {Fine-Grained Semantic Clothing Segmentation and Visual Similarity Retrieval with SegFormer-B2 and Self-Supervised DINOv2},
  author    = {R. Rikesh Kanna and S. Nithya},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR) Demonstrations},
  year      = {2026},
  pages     = {1--8}
}`;

export default function CitationSection() {
  const [copied, setCopied] = useState(false);

  const handleCopy = () => {
    navigator.clipboard.writeText(BIBTEX);
    setCopied(true);
    setTimeout(() => setCopied(false), 2500);
  };

  return (
    <section className="conf-section conf-section--citation" id="bibtex">
      <div className="section-header">
        <span className="section-eyebrow">RESEARCH ATTRIBUTION &amp; CITATION</span>
        <h2 className="section-title">BibTeX Citation</h2>
        <p className="section-desc">
          If you utilize this pipeline, SegFormer-B2 weights, or DINOv2/FAISS retrieval framework in your research,
          please cite the project:
        </p>
      </div>

      <div className="bibtex-box">
        <div className="bibtex-box__header">
          <span className="bibtex-box__badge">BibTeX Format</span>
          <button className="copy-btn" onClick={handleCopy}>
            {copied ? "✓ Copied to Clipboard" : "📋 Copy Citation"}
          </button>
        </div>
        <pre className="bibtex-code">
          <code>{BIBTEX}</code>
        </pre>
      </div>

      <div className="acknowledgments-card">
        <h4 className="acknowledgments-title">Acknowledgements &amp; Open Source Foundations</h4>
        <p className="acknowledgments-text">
          Built upon the <strong>iMaterialist Fashion 2020 (FGVC7)</strong> benchmark dataset,
          NVIDIA's <strong>SegFormer</strong> (Xie et al., NeurIPS 2021), Meta AI's <strong>DINOv2</strong> (Oquab et al., TMLR 2023),
          and Meta Research's <strong>FAISS</strong> (Johnson et al., IEEE TBD 2019).
        </p>
      </div>

      <footer className="conf-footer">
        <div className="conf-footer__content">
          <p>© 2026 Vision &amp; Multimodal Learning Systems Lab. All models and artifacts released under Apache 2.0 / MIT license.</p>
          <p className="conf-footer__links">
            <a href="#demo">Back to Demo</a> • <a href="#architecture">Methodology</a> • <a href="#benchmarks">Benchmarks</a>
          </p>
        </div>
      </footer>
    </section>
  );
}

