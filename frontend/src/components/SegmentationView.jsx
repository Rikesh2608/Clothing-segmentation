export default function SegmentationView({ inputUrl, overlayUrl }) {
  return (
    <div className="segmentation-view">
      <figure>
        <img src={inputUrl} alt="Original upload" />
        <figcaption>Original Image</figcaption>
      </figure>
      <figure>
        <img src={overlayUrl} alt="Segmentation overlay" />
        <figcaption>Segmentation Overlay</figcaption>
      </figure>
    </div>
  );
}
