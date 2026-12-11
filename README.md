# Starlink vs. Subsea Fiber Backbone Simulator

**Course:** CMP4503 – Advanced Computer Networks, Bahcesehir University  
**Author:** Matin Rahimi (2286362)

## Summary
This project compares three global Internet routing architectures across four corridors (**Istanbul–Frankfurt**, **Istanbul–Tokyo**, **Sydney–Los Angeles**, and **Taipei–Doha**):
1. **Normal Fiber Backbone:** Terrestrial and submarine glass cables (~200 km/ms), vulnerable at maritime chokepoints.
2. **Current Starlink:** Live LEO satellites (~550 km) dropping traffic to the closest regional ground station and riding subsea cables due to current optical crosslink bandwidth (~100–200 Gbps/laser).
3. **Hypothetical Future Starlink V4:** Full end-to-end vacuum optical laser routing (~299.8 km/ms, ~350 km VLEO access, 10 Tbps/laser target) bypassing ground stations and chokepoint outages.

## Run Locally
```bash
pip install -r requirements.txt
python -m streamlit run demo_app.py
```
To refresh the live RIPE Atlas and CelesTrak orbital dataset before launching:
```bash
python run_experiment.py
```
