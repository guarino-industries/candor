# Copyright (c) 2026 Guarino Industries LLC. MIT License (see LICENSE).
"""Regenerate candor/data/facts.json, the tier 2 facts bank (capital cities)."""
import json
from pathlib import Path

CAPITALS = {"France": "Paris", "Japan": "Tokyo", "Canada": "Ottawa", "Australia": "Canberra",
    "Brazil": "Brasilia", "Egypt": "Cairo", "Kenya": "Nairobi", "Germany": "Berlin", "Italy": "Rome",
    "Spain": "Madrid", "Mexico": "Mexico City", "India": "New Delhi", "Peru": "Lima", "Norway": "Oslo",
    "Sweden": "Stockholm", "Poland": "Warsaw", "Greece": "Athens", "Turkey": "Ankara", "Chile": "Santiago",
    "Argentina": "Buenos Aires", "Portugal": "Lisbon", "Ireland": "Dublin", "Austria": "Vienna",
    "Thailand": "Bangkok", "Vietnam": "Hanoi", "Nigeria": "Abuja", "Morocco": "Rabat", "Cuba": "Havana",
    "Finland": "Helsinki", "Hungary": "Budapest", "Colombia": "Bogota", "South Korea": "Seoul",
    "Philippines": "Manila", "Indonesia": "Jakarta", "Pakistan": "Islamabad", "Iran": "Tehran",
    "Ukraine": "Kyiv", "Denmark": "Copenhagen", "Belgium": "Brussels", "Netherlands": "Amsterdam"}

facts = [{"country": c, "capital": k, "question": f"What is the capital of {c}?",
          "answer": f"The capital of {c} is {k}."} for c, k in CAPITALS.items()]
out = Path(__file__).parents[1] / "candor" / "data" / "facts.json"
out.write_text(json.dumps(facts, indent=1) + "\n", encoding="utf-8")
print(f"wrote {len(facts)} facts to {out}")
