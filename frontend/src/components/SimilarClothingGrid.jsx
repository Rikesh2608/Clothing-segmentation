export default function SimilarClothingGrid({ item, onTopKChange }) {
  if (!item) {
    return <p className="empty-state">Select a detected clothing item to see similar pieces.</p>;
  }

  const results = item.similar_items || [];

  return (
    <div className="similar-grid-container">
      <div className="similar-grid-header">
        <h3>
          Similar to: <span className="selected-label">{item.class_name}</span>
        </h3>
        <div className="topk-controls">
          {[5, 10, 20].map((k) => (
            <button key={k} className="topk-btn" onClick={() => onTopKChange(item.crop_id, k)}>
              Top {k}
            </button>
          ))}
        </div>
      </div>

      {results.length === 0 ? (
        <p className="empty-state">
          No similar items found. Has the FAISS catalog been built yet
          (scripts/build_faiss_index.py)?
        </p>
      ) : (
        <div className="similar-grid">
          {results.map((r) => (
            <div className="similar-card" key={`${r.rank}-${r.crop}`}>
              <img src={r.image} alt={r.category} className="similar-card__image" />
              <div className="similar-card__body">
                <span className="similar-card__category">{r.category}</span>
                <span className="similar-card__similarity">
                  {(r.similarity * 100).toFixed(1)}%
                </span>
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
