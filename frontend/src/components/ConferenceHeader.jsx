export default function ConferenceHeader({ healthData }) {
  const isHealthy = healthData?.status === "ok";
  const catalogSize = healthData?.catalog_size ? healthData.catalog_size.toLocaleString() : "273,416";
  const device = healthData?.device?.toUpperCase() || "CPU";

  return (
    <header className="conf-header">
      <div className="conf-header__topbar">
        <div className="conf-badge-group">
          <span className="conf-badge conf-badge--track">CVPR 2026 RESEARCH DEMO</span>
          <span className="conf-badge conf-badge--session">Oral &amp; Poster Track</span>
        </div>
        <div className="conf-status-pill">
          <span className={`status-dot ${isHealthy ? "status-dot--active" : ""}`} />
          <span className="conf-status-text">
            {isHealthy ? `Model Online (${device} • ${catalogSize} items indexed)` : "Connecting to Model..."}
          </span>
        </div>
      </div>

      <nav className="conf-nav">
        <div className="conf-nav__brand">
          <span className="conf-nav__logo">ClothSeg-Retrieval</span>
          <span className="conf-nav__version">v2.1 • Research Release</span>
        </div>

        <ul className="conf-nav__links">
          <li><a href="#demo" className="conf-nav__link">Live Demo</a></li>
          <li><a href="#architecture" className="conf-nav__link">Architecture</a></li>
          <li><a href="#benchmarks" className="conf-nav__link">Benchmarks</a></li>
          <li><a href="#taxonomy" className="conf-nav__link">47 Taxonomy</a></li>
          <li><a href="#bibtex" className="conf-nav__link">Citation</a></li>
        </ul>

        <div className="conf-nav__actions">
          <a
            href="https://github.com"
            target="_blank"
            rel="noreferrer"
            className="action-btn action-btn--secondary"
          >
            <svg width="15" height="15" viewBox="0 0 24 24" fill="currentColor">
              <path d="M12 0C5.37 0 0 5.37 0 12c0 5.31 3.435 9.795 8.205 11.385.6.105.825-.255.825-.57 0-.285-.015-1.23-.015-2.235-3.015.555-3.795-.735-4.035-1.41-.135-.345-.72-1.41-1.23-1.695-.42-.225-1.02-.78-.015-.795.945-.015 1.62.87 1.845 1.23 1.08 1.815 2.805 1.305 3.495.99.105-.78.42-1.305.765-1.605-2.67-.3-5.46-1.335-5.46-5.925 0-1.305.465-2.385 1.23-3.225-.12-.3-.54-1.53.12-3.18 0 0 1.005-.315 3.3 1.23.96-.27 1.98-.405 3-.405s2.04.135 3 .405c2.295-1.56 3.3-1.23 3.3-1.23.66 1.65.24 2.88.12 3.18.765.84 1.23 1.905 1.23 3.225 0 4.605-2.805 5.625-5.475 5.925.435.375.81 1.095.81 2.22 0 1.605-.015 2.895-.015 3.3 0 .315.225.69.825.57A12.02 12.02 0 0024 12c0-6.63-5.37-12-12-12z"/>
            </svg>
            Code
          </a>
          <a
            href="#demo"
            className="action-btn action-btn--primary"
          >
            ⚡ Test Model
          </a>
        </div>
      </nav>
    </header>
  );
}

