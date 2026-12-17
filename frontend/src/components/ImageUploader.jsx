import { useCallback, useRef, useState } from "react";

const ACCEPTED_TYPES = ["image/jpeg", "image/png"];

export default function ImageUploader({ onFileSelected, disabled }) {
  const [previewUrl, setPreviewUrl] = useState(null);
  const [dragActive, setDragActive] = useState(false);
  const inputRef = useRef(null);

  const handleFile = useCallback(
    (file) => {
      if (!file || !ACCEPTED_TYPES.includes(file.type)) return;
      setPreviewUrl(URL.createObjectURL(file));
      onFileSelected(file);
    },
    [onFileSelected]
  );

  return (
    <div
      className={`uploader ${dragActive ? "uploader--active" : ""}`}
      onDragOver={(e) => {
        e.preventDefault();
        setDragActive(true);
      }}
      onDragLeave={() => setDragActive(false)}
      onDrop={(e) => {
        e.preventDefault();
        setDragActive(false);
        handleFile(e.dataTransfer.files?.[0]);
      }}
      onClick={() => !disabled && inputRef.current?.click()}
    >
      <input
        ref={inputRef}
        type="file"
        accept={ACCEPTED_TYPES.join(",")}
        hidden
        disabled={disabled}
        onChange={(e) => handleFile(e.target.files?.[0])}
      />
      {previewUrl ? (
        <img className="uploader__preview" src={previewUrl} alt="Selected upload preview" />
      ) : (
        <div className="uploader__placeholder">
          <span className="uploader__icon">📷</span>
          <p>Drag &amp; drop a photo here, or click to choose one</p>
          <p className="uploader__hint">JPG or PNG, up to 16MB</p>
        </div>
      )}
    </div>
  );
}
