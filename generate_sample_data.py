"""Generate made-up weekly forecast vs. actual data for an outdoor resin products catalog.

Every SKU, number and retailer here is fictional. A few SKUs get a planted problem
so the triage tool can be scored against a known answer key.

Run:  python generate_sample_data.py
Writes: data/sales_forecast.csv, data/sku_master.csv and data/answer_key.csv
"""
from pathlib import Path
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
OUT = Path(__file__).parent / "data"
OUT.mkdir(exist_ok=True)

WEEKS = pd.date_range(end="2026-12-12", periods=52, freq="W-SAT")
EVAL_WEEKS = 13  # the last quarter is what the planner reviews

# (sku, description, category, base weekly units, seasonality strength)
CATALOG = [
    ("DB-120-BR", "Deck Box 120 gal, Brown", "Deck Boxes", 420, 0.6),
    ("DB-150-GR", "Deck Box 150 gal, Graphite", "Deck Boxes", 310, 0.6),
    ("DB-070-BE", "Deck Box 70 gal, Beige", "Deck Boxes", 260, 0.5),
    ("DB-230-BR", "Deck Box 230 gal, Brown", "Deck Boxes", 140, 0.6),
    ("SH-0604-GR", "Storage Shed 6x4, Graphite", "Sheds", 95, 0.7),
    ("SH-0705-BE", "Storage Shed 7x5, Beige", "Sheds", 70, 0.7),
    ("SH-0806-GR", "Storage Shed 8x6, Graphite", "Sheds", 55, 0.7),
    ("SH-1008-BR", "Storage Shed 10x8, Brown", "Sheds", 30, 0.7),
    ("SH-0402-GR", "Vertical Shed 4x2, Graphite", "Sheds", 85, 0.5),
    ("PF-CH-01", "Patio Lounge Chair, Graphite", "Patio Furniture", 380, 0.8),
    ("PF-SF-02", "Patio Loveseat, Brown", "Patio Furniture", 120, 0.8),
    ("PF-TB-03", "Patio Side Table w/ Cooler", "Patio Furniture", 290, 0.8),
    ("PF-SET-04", "4-Piece Conversation Set", "Patio Furniture", 75, 0.8),
    ("PF-BN-05", "Garden Bench 2-Seat, Brown", "Patio Furniture", 110, 0.7),
    ("PL-RB-01", "Raised Garden Bed, Large", "Garden", 210, 0.7),
    ("PL-PT-02", "Planter Box w/ Trellis", "Garden", 160, 0.7),
    ("PL-CP-03", "Composter 90 gal", "Garden", 65, 0.5),
    ("TS-RL-01", "Rolling Tool Chest 26 in", "Tool Storage", 230, 0.1),
    ("TS-WB-02", "Folding Work Bench", "Tool Storage", 180, 0.1),
    ("TS-OR-03", "Small Parts Organizer 22-bin", "Tool Storage", 340, 0.1),
    ("TS-BX-04", "Tool Box 19 in", "Tool Storage", 450, 0.1),
    ("TS-SH-05", "Garage Cabinet, Tall", "Tool Storage", 90, 0.1),
    ("CO-CL-01", "Cool Bar Table Cooler", "Coolers", 150, 0.9),
    ("CO-RL-02", "Rolling Cooler 60 qt", "Coolers", 120, 0.9),
    ("GB-BN-01", "Trash Can Storage, 2-Bin", "Garbage Storage", 70, 0.3),
    ("DB-090-NEW", "Deck Box 90 gal, Slate (new 2026)", "Deck Boxes", 200, 0.5),
]

# Simulated wholesale price, unit cost and supplier lead time per SKU (all made up)
# sku: (unit_price_usd, unit_cost_usd, lead_time_weeks)
FINANCIALS = {
    "DB-120-BR": (78, 46, 6), "DB-150-GR": (98, 58, 6), "DB-070-BE": (52, 30, 6), "DB-230-BR": (135, 82, 8),
    "SH-0604-GR": (420, 275, 10), "SH-0705-BE": (560, 365, 10), "SH-0806-GR": (780, 505, 12),
    "SH-1008-BR": (1150, 760, 12), "SH-0402-GR": (260, 165, 8),
    "PF-CH-01": (64, 37, 8), "PF-SF-02": (145, 88, 8), "PF-TB-03": (58, 33, 6), "PF-SET-04": (310, 195, 10),
    "PF-BN-05": (120, 72, 8), "PL-RB-01": (48, 27, 6), "PL-PT-02": (55, 31, 6), "PL-CP-03": (70, 42, 6),
    "TS-RL-01": (88, 52, 6), "TS-WB-02": (72, 43, 6), "TS-OR-03": (26, 14, 4), "TS-BX-04": (18, 10, 4),
    "TS-SH-05": (190, 118, 8), "CO-CL-01": (95, 56, 8), "CO-RL-02": (75, 44, 8), "GB-BN-01": (150, 92, 8),
    "DB-090-NEW": (68, 40, 6),
}

# Planted problems in the last 13 weeks. This is the answer key.
PLANTED = {
    "PF-CH-01": "over_forecast",    # demand faded, forecast kept at last year's level
    "TS-OR-03": "under_forecast",   # social media hit, demand stepped up ~45%
    "DB-150-GR": "promo_missed",    # 3-week retailer promo not loaded in forecast
    "SH-0806-GR": "stockout",       # supply gap: shelves empty, sales drop to near zero
    "DB-090-NEW": "new_item_volatility",  # launched 10 weeks ago, forecast is a flat guess
    "TS-WB-02": "over_forecast",
    "PL-RB-01": "promo_missed",
}


def season_index(weeks, strength):
    # Peak in late May, low in late November
    doy = weeks.dayofyear.values
    return 1 + strength * np.cos(2 * np.pi * (doy - 145) / 365)


rows = []
for sku, desc, cat, base, strength in CATALOG:
    s = season_index(WEEKS, strength)
    true_demand = base * s * rng.normal(1, 0.08, len(WEEKS))
    forecast = base * s * rng.normal(1, 0.05, len(WEEKS))  # a decent baseline forecast
    promo = np.zeros(len(WEEKS), dtype=int)
    on_hand = true_demand * rng.uniform(2.5, 4.0, len(WEEKS))  # weeks of cover in units
    issue = PLANTED.get(sku)
    ev = slice(len(WEEKS) - EVAL_WEEKS, len(WEEKS))

    if issue == "over_forecast":
        true_demand[ev] *= 0.62
    elif issue == "under_forecast":
        true_demand[ev] *= 1.45
        on_hand[ev] = true_demand[ev] * 1.2
    elif issue == "promo_missed":
        idx = np.arange(len(WEEKS))[ev][4:7]
        true_demand[idx] *= 2.3
        promo[idx] = 1
    elif issue == "stockout":
        idx = np.arange(len(WEEKS))[ev][5:10]
        on_hand[idx] = 0
        true_demand[idx] *= rng.uniform(0.02, 0.08, len(idx))  # only stragglers sell
    elif issue == "new_item_volatility":
        launch = len(WEEKS) - 10
        true_demand[:launch] = 0
        forecast[:launch] = 0
        on_hand[:launch] = 0
        forecast[launch:] = base * 0.9  # flat launch guess
        true_demand[launch:] = base * rng.choice([0.4, 0.7, 1.6, 2.0, 1.1], 10) * rng.normal(1, 0.1, 10)
        on_hand[launch:] = base * 3

    for i, wk in enumerate(WEEKS):
        rows.append({
            "week_ending": wk.date().isoformat(),
            "sku": sku,
            "description": desc,
            "category": cat,
            "forecast_units": int(round(max(forecast[i], 0))),
            "actual_units": int(round(max(true_demand[i], 0))),
            "on_hand_units": int(round(max(on_hand[i], 0))),
            "promo_flag": int(promo[i]),
        })

df = pd.DataFrame(rows)
df.to_csv(OUT / "sales_forecast.csv", index=False)
pd.DataFrame(
    [{"sku": sku, "unit_price_usd": p, "unit_cost_usd": c, "lead_time_weeks": lt}
     for sku, (p, c, lt) in FINANCIALS.items()]
).to_csv(OUT / "sku_master.csv", index=False)
pd.DataFrame(
    [{"sku": k, "planted_issue": v} for k, v in PLANTED.items()]
).to_csv(OUT / "answer_key.csv", index=False)
print(f"Wrote {len(df):,} rows for {df.sku.nunique()} SKUs to {OUT/'sales_forecast.csv'}")
print(f"Planted {len(PLANTED)} known issues in {OUT/'answer_key.csv'}")
