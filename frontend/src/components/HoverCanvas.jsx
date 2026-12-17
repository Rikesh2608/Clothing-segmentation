import { useCallback, useEffect, useRef, useState } from "react";

export default function HoverCanvas({
  imageUrl,
  items,
  activeCropId,
  onHoverItem,
  isManualBoxMode = false,
  onManualCrop,
}) {
  const containerRef = useRef(null);
  const imgRef = useRef(null);
  const [naturalSize, setNaturalSize] = useState(null);
  const [renderedSize, setRenderedSize] = useState(null);

  // Manual ROI box drawing state
  const [isDrawing, setIsDrawing] = useState(false);
  const [startPoint, setStartPoint] = useState(null);
  const [currentBox, setCurrentBox] = useState(null);

  const updateRenderedSize = useCallback(() => {
    if (containerRef.current) {
      const rect = containerRef.current.getBoundingClientRect();
      setRenderedSize({ width: rect.width, height: rect.height });
    }
  }, []);

  useEffect(() => {
    updateRenderedSize();
    if (!containerRef.current || typeof ResizeObserver === "undefined") return;
    const observer = new ResizeObserver(updateRenderedSize);
    observer.observe(containerRef.current);
    return () => observer.disconnect();
  }, [updateRenderedSize, imageUrl]);

  const handleImgLoad = (e) => {
    setNaturalSize({ width: e.target.naturalWidth, height: e.target.naturalHeight });
    updateRenderedSize();
  };

  const scale =
    naturalSize && renderedSize && naturalSize.width > 0 && naturalSize.height > 0
      ? {
          x: renderedSize.width / naturalSize.width,
          y: renderedSize.height / naturalSize.height,
        }
      : null;

  // Mouse handlers for manual drawing mode
  const handleMouseDown = (e) => {
    if (!isManualBoxMode || !containerRef.current) return;
    const rect = containerRef.current.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;
    setIsDrawing(true);
    setStartPoint({ x, y });
    setCurrentBox({ x, y, width: 0, height: 0 });
  };

  const handleMouseMove = (e) => {
    if (!isDrawing || !startPoint || !containerRef.current) return;
    const rect = containerRef.current.getBoundingClientRect();
    const currentX = Math.max(0, Math.min(rect.width, e.clientX - rect.left));
    const currentY = Math.max(0, Math.min(rect.height, e.clientY - rect.top));

    const x = Math.min(startPoint.x, currentX);
    const y = Math.min(startPoint.y, currentY);
    const width = Math.abs(currentX - startPoint.x);
    const height = Math.abs(currentY - startPoint.y);

    setCurrentBox({ x, y, width, height });
  };

  const handleMouseUp = async () => {
    if (!isDrawing || !currentBox || !scale || !imgRef.current) {
      setIsDrawing(false);
      return;
    }
    setIsDrawing(false);

    // Filter tiny clicks
    if (currentBox.width < 20 || currentBox.height < 20) {
      setCurrentBox(null);
      return;
    }

    // Convert rendered box to natural image pixel coordinates
    const natX = Math.round(currentBox.x / scale.x);
    const natY = Math.round(currentBox.y / scale.y);
    const natW = Math.round(currentBox.width / scale.x);
    const natH = Math.round(currentBox.height / scale.y);

    try {
      const offCanvas = document.createElement("canvas");
      offCanvas.width = natW;
      offCanvas.height = natH;
      const ctx = offCanvas.getContext("2d");
      ctx.drawImage(imgRef.current, natX, natY, natW, natH, 0, 0, natW, natH);

      offCanvas.toBlob((blob) => {
        if (blob && onManualCrop) {
          const file = new File([blob], "manual_crop.png", { type: "image/png" });
          onManualCrop(file, { x: natX, y: natY, width: natW, height: natH });
        }
      }, "image/png");
    } catch (err) {
      console.warn("Failed to extract manual crop:", err);
    }
  };

  return (
    <div
      className={`hover-canvas ${isManualBoxMode ? "hover-canvas--drawing" : ""}`}
      ref={containerRef}
      onMouseDown={handleMouseDown}
      onMouseMove={handleMouseMove}
      onMouseUp={handleMouseUp}
    >
      <img
        ref={imgRef}
        src={imageUrl}
        alt="Segmentation overlay"
        className="hover-canvas__image"
        onLoad={handleImgLoad}
        draggable={false}
        crossOrigin="anonymous"
      />

      {/* Normal mode: Detected garment hover/click zones */}
      {!isManualBoxMode &&
        scale &&
        items.map((item) => {
          const [xMin, yMin, xMax, yMax] = item.bbox;
          const style = {
            left: xMin * scale.x,
            top: yMin * scale.y,
            width: Math.max(0, (xMax - xMin) * scale.x),
            height: Math.max(0, (yMax - yMin) * scale.y),
          };
          const isActive = item.crop_id === activeCropId;

          return (
            <div
              key={item.crop_id}
              className={`hover-zone ${isActive ? "hover-zone--active" : ""}`}
              style={style}
              onMouseEnter={() => onHoverItem(item.crop_id)}
              onMouseLeave={() => onHoverItem(null)}
              onFocus={() => onHoverItem(item.crop_id)}
              onBlur={() => onHoverItem(null)}
              onClick={() => onHoverItem(item.crop_id)}
              tabIndex={0}
              role="button"
              aria-label={`Show items similar to ${item.class_name}`}
            >
              {isActive && (
                <span className="hover-zone__label">
                  {item.class_name} ({Math.round((item.confidence || 0) * 100)}%)
                </span>
              )}
            </div>
          );
        })}

      {/* Manual mode: Active drawn bounding box */}
      {isManualBoxMode && currentBox && (
        <div
          className="manual-roi-box"
          style={{
            left: currentBox.x,
            top: currentBox.y,
            width: currentBox.width,
            height: currentBox.height,
          }}
        >
          <span className="manual-roi-label">Custom Query ROI</span>
        </div>
      )}

      {!scale && <div className="hover-canvas__loading">Loading image…</div>}
    </div>
  );
}
