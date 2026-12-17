import { useState, useEffect } from "react";
import { fetchTaxonomy } from "../services/api.js";

// Static fallback data covering all 17 consolidated groups and 46 FGVC7 classes
const DEFAULT_CONSOLIDATED_GROUPS = [
  {
    id: "tops_and_shirts",
    name: "Tops & Shirts",
    supercategory: "Upper Body Garments",
    icon: "👔",
    description: "Button-down shirts, blouses, t-shirts, tops, and casual sweatshirts.",
    members: ["shirt, blouse", "top, t-shirt, sweatshirt"],
  },
  {
    id: "sweaters_and_knitwear",
    name: "Sweaters & Knitwear",
    supercategory: "Upper Body Garments",
    icon: "🧶",
    description: "Knit pullovers, sweaters, cardigans, and woollen tops.",
    members: ["sweater", "cardigan"],
  },
  {
    id: "jackets_and_outerwear",
    name: "Jackets & Outerwear",
    supercategory: "Outerwear & Layers",
    icon: "🧥",
    description: "Tailored blazers, jackets, utility vests, winter coats, and capes.",
    members: ["jacket", "vest", "coat", "cape"],
  },
  {
    id: "dresses_and_jumpsuits",
    name: "Dresses & Jumpsuits",
    supercategory: "Full Body Garments",
    icon: "👗",
    description: "One-piece dresses, gowns, and full jumpsuits/rompers.",
    members: ["dress", "jumpsuit"],
  },
  {
    id: "pants_and_trousers",
    name: "Pants & Trousers",
    supercategory: "Lower Body Garments",
    icon: "👖",
    description: "Denim jeans, tailored trousers, chinos, and sweatpants.",
    members: ["pants"],
  },
  {
    id: "shorts",
    name: "Shorts",
    supercategory: "Lower Body Garments",
    icon: "🩳",
    description: "Casual, athletic, and tailored shorts.",
    members: ["shorts"],
  },
  {
    id: "skirts",
    name: "Skirts",
    supercategory: "Lower Body Garments",
    icon: "💃",
    description: "Mini, midi, pleated, and maxi skirts.",
    members: ["skirt"],
  },
  {
    id: "footwear",
    name: "Footwear",
    supercategory: "Footwear & Legs",
    icon: "👞",
    description: "Leather shoes, dress shoes, sneakers, boots, and sandals.",
    members: ["shoe"],
  },
  {
    id: "hosiery_and_socks",
    name: "Hosiery & Socks",
    supercategory: "Footwear & Legs",
    icon: "🧦",
    description: "Crew/ankle socks, sheer tights, stockings, and leg warmers.",
    members: ["sock", "tights, stockings", "leg warmer"],
  },
  {
    id: "bags_and_wallets",
    name: "Bags & Wallets",
    supercategory: "Accessories & Carries",
    icon: "👜",
    description: "Handbags, shoulder bags, totes, clutches, and wallets.",
    members: ["bag, wallet"],
  },
  {
    id: "headwear_and_eyewear",
    name: "Headwear & Eyewear",
    supercategory: "Head & Face",
    icon: "👒",
    description: "Hats, caps, sunglasses, spectacles, headbands, and hair accessories.",
    members: ["hat", "glasses", "headband, head covering, hair accessory"],
  },
  {
    id: "neckwear_and_scarves",
    name: "Neckwear & Scarves",
    supercategory: "Neck & Chest",
    icon: "🧣",
    description: "Neckties, bowties, winter scarves, and silk bandanas.",
    members: ["tie", "scarf"],
  },
  {
    id: "belts_and_handwear",
    name: "Belts & Handwear",
    supercategory: "Small Accessories",
    icon: "⌚",
    description: "Waist belts, leather/knit gloves, wristwatches, and umbrellas.",
    members: ["belt", "glove", "watch", "umbrella"],
  },
  {
    id: "collars_and_necklines",
    name: "Collars & Necklines",
    supercategory: "Garment Sub-Parts",
    icon: "✂️",
    description: "Shirt collars, suit lapels, decorative necklines, and attached hoods.",
    members: ["collar", "lapel", "neckline", "hood"],
  },
  {
    id: "sleeves_and_pockets",
    name: "Sleeves & Pockets",
    supercategory: "Garment Sub-Parts",
    icon: "🪡",
    description: "Garment sleeves, patch/welt pockets, and shoulder epaulettes.",
    members: ["sleeve", "pocket", "epaulette"],
  },
  {
    id: "closures_and_fasteners",
    name: "Closures & Fasteners",
    supercategory: "Hardware & Closures",
    icon: "🔗",
    description: "Functional zippers and belt/strap buckles.",
    members: ["zipper", "buckle"],
  },
  {
    id: "trims_and_embellishments",
    name: "Trims & Embellishments",
    supercategory: "Decorative Details",
    icon: "✨",
    description: "Decorative appliques, beads, bows, ribbon fringes, rivets, ruffles, sequins, and tassels.",
    members: ["applique", "bead", "bow", "flower", "fringe", "ribbon", "rivet", "ruffle", "sequin", "tassel"],
  },
];

export default function TaxonomyExplorer() {
  const [filterQuery, setFilterQuery] = useState("");
  const [selectedSupercategory, setSelectedSupercategory] = useState("all");
  const [viewMode, setViewMode] = useState("consolidated"); // "consolidated" | "raw"
  const [taxonomyData, setTaxonomyData] = useState(null);

  useEffect(() => {
    let isMounted = true;
    fetchTaxonomy()
      .then((res) => {
        if (isMounted && res?.taxonomy) {
          setTaxonomyData(res.taxonomy);
        }
      })
      .catch(() => {
        // Fallback to static defaults
      });
    return () => {
      isMounted = false;
    };
  }, []);

  const categories = taxonomyData?.categories || DEFAULT_CONSOLIDATED_GROUPS;
  const totalRawClasses = taxonomyData?.total_raw_classes || 46;
  const totalConsolidated = categories.length;
  const reductionPct = taxonomyData?.reduction_percentage || 63.0;

  // Derive unique supercategories
  const supercategories = ["all", ...new Set(categories.map((c) => c.supercategory))];

  // Flat list of all 46 raw classes with mapped consolidated info
  const rawClassesList = [];
  categories.forEach((cat) => {
    const members = Array.isArray(cat.members) ? cat.members : [];
    members.forEach((m) => {
      const name = typeof m === "string" ? m : m.name;
      const count = typeof m === "object" ? m.item_count : 0;
      rawClassesList.push({
        name,
        count,
        parentCategory: cat.name,
        supercategory: cat.supercategory,
        icon: cat.icon,
      });
    });
  });

  return (
    <section className="conf-section" id="taxonomy">
      <div className="section-header">
        <span className="section-eyebrow">ONTOLOGY ARCHITECTURE &amp; TAXONOMY REDUCTION</span>
        <h2 className="section-title">Virtual Taxonomy Mapping (46 → 17 Categories)</h2>
        <p className="section-desc">
          Consolidates the 46 fine-grained iMaterialist FGVC7 classes into 17 balanced,
          e-commerce aligned macro-categories without requiring model retraining. Enables cross-synonym
          visual retrieval (e.g. blouses ↔ t-shirts, coats ↔ jackets) while aggregating probability mass.
        </p>
      </div>

      {/* Reduction Highlights Metric Bar */}
      <div className="taxonomy-metrics-bar">
        <div className="taxonomy-metric-card">
          <span className="tax-metric-val">{totalRawClasses}</span>
          <span className="tax-metric-label">Raw FGVC7 Classes</span>
          <span className="tax-metric-sub">Fine-Grained Model Logits</span>
        </div>
        <div className="taxonomy-metric-card taxonomy-metric-card--arrow">
          <span className="tax-metric-arrow">➔</span>
        </div>
        <div className="taxonomy-metric-card">
          <span className="tax-metric-val">{totalConsolidated}</span>
          <span className="tax-metric-label">Consolidated Groups</span>
          <span className="tax-metric-sub">Intuitive Macro Taxonomy</span>
        </div>
        <div className="taxonomy-metric-card">
          <span className="tax-metric-val tax-metric-val--highlight">-{reductionPct}%</span>
          <span className="tax-metric-label">Complexity Reduction</span>
          <span className="tax-metric-sub">Zero Retraining Required</span>
        </div>
        <div className="taxonomy-metric-card">
          <span className="tax-metric-val">273,416</span>
          <span className="tax-metric-label">Indexed Catalog Items</span>
          <span className="tax-metric-sub">Fast Inverted Candidate Search</span>
        </div>
      </div>

      {/* Controls & Filter */}
      <div className="taxonomy-controls">
        <div className="taxonomy-search">
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
            <circle cx="11" cy="11" r="8"/>
            <line x1="21" y1="21" x2="16.65" y2="16.65"/>
          </svg>
          <input
            type="text"
            placeholder="Search category, garment or trim (e.g. lapel, knitwear, jacket, collar)..."
            value={filterQuery}
            onChange={(e) => setFilterQuery(e.target.value)}
          />
          {filterQuery && (
            <button className="search-clear-btn" onClick={() => setFilterQuery("")}>✕</button>
          )}
        </div>

        {/* View Switcher: Consolidated vs Raw */}
        <div className="taxonomy-view-toggle">
          <button
            className={`view-toggle-btn ${viewMode === "consolidated" ? "view-toggle-btn--active" : ""}`}
            onClick={() => setViewMode("consolidated")}
          >
            Consolidated Taxonomy ({totalConsolidated} Macro Groups)
          </button>
          <button
            className={`view-toggle-btn ${viewMode === "raw" ? "view-toggle-btn--active" : ""}`}
            onClick={() => setViewMode("raw")}
          >
            Raw FGVC7 Classes ({totalRawClasses} Classes)
          </button>
        </div>

        {/* Supercategory Filter Pills */}
        <div className="taxonomy-filter-pills">
          {supercategories.map((sc) => (
            <button
              key={sc}
              className={`filter-pill ${selectedSupercategory === sc ? "filter-pill--active" : ""}`}
              onClick={() => setSelectedSupercategory(sc)}
            >
              {sc === "all" ? "All Sections" : sc}
            </button>
          ))}
        </div>
      </div>

      {/* Consolidated View */}
      {viewMode === "consolidated" && (
        <div className="taxonomy-groups-grid">
          {categories
            .filter((cat) => selectedSupercategory === "all" || cat.supercategory === selectedSupercategory)
            .filter((cat) => {
              if (!filterQuery) return true;
              const q = filterQuery.toLowerCase();
              const matchTitle = cat.name.toLowerCase().includes(q);
              const matchDesc = cat.description.toLowerCase().includes(q);
              const members = Array.isArray(cat.members) ? cat.members : [];
              const matchMember = members.some((m) =>
                (typeof m === "string" ? m : m.name).toLowerCase().includes(q)
              );
              return matchTitle || matchDesc || matchMember;
            })
            .map((cat) => {
              const members = Array.isArray(cat.members) ? cat.members : [];
              return (
                <div key={cat.id || cat.name} className="taxonomy-group-card">
                  <div className="taxonomy-group-card__header">
                    <div className="taxonomy-card-left">
                      <span className="taxonomy-group-icon">{cat.icon}</span>
                      <div>
                        <h4 className="taxonomy-group-title">{cat.name}</h4>
                        <span className="taxonomy-group-supercat">{cat.supercategory}</span>
                      </div>
                    </div>
                    {cat.total_items > 0 ? (
                      <span className="taxonomy-group-count">{cat.total_items.toLocaleString()} Items</span>
                    ) : (
                      <span className="taxonomy-group-count">{members.length} Raw Classes</span>
                    )}
                  </div>

                  <p className="taxonomy-group-desc">{cat.description}</p>

                  <div className="taxonomy-members-section">
                    <span className="taxonomy-members-label">Aggregated FGVC7 Classes:</span>
                    <div className="taxonomy-tags-wrap">
                      {members.map((m) => {
                        const mName = typeof m === "string" ? m : m.name;
                        const mCount = typeof m === "object" && m.item_count ? m.item_count : null;
                        return (
                          <span key={mName} className="taxonomy-tag">
                            <span className="taxonomy-tag__name">{mName}</span>
                            {mCount !== null && (
                              <span className="taxonomy-tag__count">({mCount.toLocaleString()})</span>
                            )}
                          </span>
                        );
                      })}
                    </div>
                  </div>
                </div>
              );
            })}
        </div>
      )}

      {/* Raw Classes View */}
      {viewMode === "raw" && (
        <div className="raw-classes-grid">
          {rawClassesList
            .filter((rc) => selectedSupercategory === "all" || rc.supercategory === selectedSupercategory)
            .filter((rc) => {
              if (!filterQuery) return true;
              const q = filterQuery.toLowerCase();
              return rc.name.toLowerCase().includes(q) || rc.parentCategory.toLowerCase().includes(q);
            })
            .map((rc) => (
              <div key={rc.name} className="raw-class-chip">
                <span className="raw-class-icon">{rc.icon}</span>
                <div className="raw-class-info">
                  <span className="raw-class-name">{rc.name}</span>
                  <span className="raw-class-parent">↳ {rc.parentCategory}</span>
                </div>
                {rc.count > 0 && (
                  <span className="raw-class-count">{rc.count.toLocaleString()}</span>
                )}
              </div>
            ))}
        </div>
      )}
    </section>
  );
}
