export default function ClothingItemList({ items, selectedCropId, onSelect }) {
  if (!items || items.length === 0) {
    return <p className="empty-state">No clothing items were detected in this image.</p>;
  }

  return (
    <div className="item-list">
      {items.map((item) => (
        <button
          key={item.crop_id}
          className={`item-chip ${item.crop_id === selectedCropId ? "item-chip--selected" : ""}`}
          onClick={() => onSelect(item.crop_id)}
        >
          <img src={item.crop_url} alt={item.class_name} className="item-chip__thumb" />
          <span className="item-chip__label">{item.class_name}</span>
          {item.confidence != null && (
            <span className="item-chip__confidence">{Math.round(item.confidence * 100)}%</span>
          )}
        </button>
      ))}
    </div>
  );
}
