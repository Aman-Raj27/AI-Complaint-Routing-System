"""
setup.py - Project Bootstrap
Creates directory structure, generates synthetic officers and training data.
Run once before training: python setup.py
"""

import os
import json
import csv
import random
from pathlib import Path

# ── Directory scaffold ────────────────────────────────────────────────────────
DIRS = ["data", "models", "src", "audio_input"]

def create_dirs():
    for d in DIRS:
        Path(d).mkdir(parents=True, exist_ok=True)
    print("[setup] Directory structure created:", DIRS)


# ── Officers definition ───────────────────────────────────────────────────────
OFFICERS = [
    {
        "id": "OFF001",
        "name": "Priya Sharma",
        "dept": "Infrastructure & Public Works",
        "expertise_tags": [
            "road damage", "pothole", "broken road", "infrastructure",
            "highway", "construction", "street repair", "bridge", "drainage"
        ],
        "active_cases": 3,
        "avg_resolution_days": 5.2
    },
    {
        "id": "OFF002",
        "name": "Arjun Mehta",
        "dept": "Utilities & Sanitation",
        "expertise_tags": [
            "water supply", "water leakage", "sewage", "garbage",
            "waste management", "pipeline", "plumbing", "drainage blockage",
            "water contamination", "flood"
        ],
        "active_cases": 5,
        "avg_resolution_days": 3.8
    },
    {
        "id": "OFF003",
        "name": "Sunita Rao",
        "dept": "Electricity & Power",
        "expertise_tags": [
            "power outage", "electricity failure", "streetlight",
            "electrical fault", "transformer", "voltage fluctuation",
            "wiring issue", "blackout", "meter problem"
        ],
        "active_cases": 2,
        "avg_resolution_days": 2.1
    },
    {
        "id": "OFF004",
        "name": "Carlos Rivera",
        "dept": "Public Safety & Law Enforcement",
        "expertise_tags": [
            "crime", "theft", "assault", "harassment", "noise complaint",
            "vandalism", "drug activity", "trespassing", "suspicious activity",
            "traffic violation", "accident"
        ],
        "active_cases": 7,
        "avg_resolution_days": 4.5
    },
    {
        "id": "OFF005",
        "name": "Neha Gupta",
        "dept": "Health & Environment",
        "expertise_tags": [
            "pollution", "air quality", "mosquito", "pest control",
            "illegal dumping", "health hazard", "smoke", "toxic waste",
            "noise pollution", "environmental damage", "stray animals"
        ],
        "active_cases": 4,
        "avg_resolution_days": 6.0
    }
]

def save_officers():
    path = Path("data/officers.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(OFFICERS, f, indent=2, ensure_ascii=False)
    print(f"[setup] Saved {len(OFFICERS)} officers → {path}")


# ── Synthetic complaint templates ─────────────────────────────────────────────
COMPLAINT_TEMPLATES = {
    "infrastructure": {
        "texts": [
            "The road near my house has a huge pothole that damaged my vehicle.",
            "Main street bridge is showing cracks and is unsafe for traffic.",
            "Construction debris blocking the pedestrian walkway on 5th avenue.",
            "Road repair work has been pending for 3 months in sector 7.",
            "Footpath is broken and elderly people are falling down.",
            "Meri gali mein sadak bahut kharab hai aur gaadh hai.", # Hindi
            "El camino principal tiene muchos baches que dañan los autos.", # Spanish
            "Street repair near market area has been ignored for weeks.",
            "Damaged road causing accidents near school zone.",
            "Highway overpass has loose concrete falling on vehicles."
        ],
        "priority_weights": {"High": 0.3, "Med": 0.5, "Low": 0.2},
        "eta_range": (3, 12)
    },
    "utilities": {
        "texts": [
            "No water supply in our area since yesterday morning.",
            "Sewage overflow on the main road causing health hazard.",
            "Garbage not collected for over a week in residential colony.",
            "Water pipe burst flooding the street near bus stand.",
            "Drainage blocked causing water logging in basement.",
            "Paani ki supply teen din se band hai.", # Hindi
            "El agua no llega desde hace dos días en mi barrio.", # Spanish
            "Garbage bin overflowing near children's park.",
            "Sewer line broken, waste water entering homes.",
            "Water meter showing wrong readings for past 2 months."
        ],
        "priority_weights": {"High": 0.4, "Med": 0.4, "Low": 0.2},
        "eta_range": (1, 8)
    },
    "electricity": {
        "texts": [
            "Power cut in entire sector since last night, no response from board.",
            "Streetlight not working on the highway for 2 weeks.",
            "Electrical sparks from transformer near residential area.",
            "Voltage fluctuation damaging household appliances.",
            "Power outage every evening between 6pm-9pm.",
            "Bijli kal raat se nahi aa rahi, generator bhi khatam ho gaya.", # Hindi
            "Hay un corte de luz en toda la manzana desde anoche.", # Spanish
            "Exposed wiring on electric pole near school.",
            "Electricity meter not working, bill showing incorrect amount.",
            "Street lights keep flickering causing road accidents at night."
        ],
        "priority_weights": {"High": 0.5, "Med": 0.3, "Low": 0.2},
        "eta_range": (1, 5)
    },
    "safety": {
        "texts": [
            "Repeated theft incidents in our housing society at night.",
            "Group of men harassing women near metro station daily.",
            "Drug peddlers operating near school premises.",
            "Road accident happened due to missing traffic signal.",
            "Suspicious package found near shopping mall entrance.",
            "Park mein raat ko ashleel harkat ho rahi hai.", # Hindi
            "Hay actividad sospechosa cerca del colegio por las noches.", # Spanish
            "Noise complaint: neighbor playing music loudly past midnight.",
            "Vandalism reported at community center, CCTV cameras broken.",
            "Stray dogs attacking people near market area."
        ],
        "priority_weights": {"High": 0.5, "Med": 0.3, "Low": 0.2},
        "eta_range": (1, 7)
    },
    "environment": {
        "texts": [
            "Illegal dumping of industrial waste near the river.",
            "Factory emitting black smoke violating pollution norms.",
            "Mosquito breeding in stagnant water near our colony.",
            "Dead animals lying on road causing smell and disease.",
            "Air quality very poor due to burning of garbage in open.",
            "Kachra jalane se poore mohalle mein dhuaan bhar gaya.", # Hindi
            "Una fábrica está lanzando humo negro cerca de las casas.", # Spanish
            "Pest infestation in public park, rats visible in daytime.",
            "Chemical smell from nearby factory making residents sick.",
            "Contaminated water in public tap, residents falling ill."
        ],
        "priority_weights": {"High": 0.3, "Med": 0.4, "Low": 0.3},
        "eta_range": (2, 10)
    }
}

CATEGORIES = list(COMPLAINT_TEMPLATES.keys())

def weighted_priority(weights: dict) -> str:
    choices = list(weights.keys())
    probs = list(weights.values())
    return random.choices(choices, weights=probs, k=1)[0]

def priority_to_days(priority: str, eta_range: tuple) -> int:
    lo, hi = eta_range
    if priority == "High":
        return random.randint(lo, lo + (hi - lo) // 3)
    elif priority == "Med":
        return random.randint(lo + (hi - lo) // 3, lo + 2 * (hi - lo) // 3)
    else:
        return random.randint(lo + 2 * (hi - lo) // 3, hi)

def generate_training_data(n: int = 100):
    rows = []
    random.seed(42)
    for i in range(1, n + 1):
        cat = random.choice(CATEGORIES)
        tmpl = COMPLAINT_TEMPLATES[cat]
        text = random.choice(tmpl["texts"])
        # Add minor variation to avoid duplicates
        suffixes = [
            "", " Please resolve urgently.", " This is an ongoing issue.",
            " Multiple residents have complained.", " Kindly take immediate action."
        ]
        text = text + random.choice(suffixes)
        priority = weighted_priority(tmpl["priority_weights"])
        days = priority_to_days(priority, tmpl["eta_range"])
        rows.append({
            "id": f"CMP{i:04d}",
            "text": text,
            "priority": priority,
            "actual_days_to_resolve": days,
            "category": cat
        })

    path = Path("data/complaints_train.csv")
    fieldnames = ["id", "text", "priority", "actual_days_to_resolve", "category"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"[setup] Generated {n} training complaints → {path}")

    # Category distribution summary
    from collections import Counter
    cats = Counter(r["category"] for r in rows)
    pris = Counter(r["priority"] for r in rows)
    print(f"        Categories: {dict(cats)}")
    print(f"        Priorities: {dict(pris)}")


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("  Complaint Auto-Routing System — Project Setup")
    print("=" * 60)
    create_dirs()
    save_officers()
    generate_training_data(100)
    print("\n[setup] ✓ All done. Next step: python train.py")