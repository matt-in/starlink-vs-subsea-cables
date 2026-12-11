import json
import math
import time
from datetime import datetime, timezone
import numpy as np
import requests
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from sgp4.api import Satrec, SatrecArray, jday
from sgp4 import omm

HEADERS = {"User-Agent": "CMP4503-Starlink-Study/1.0"}
EARTH_R_KM = 6371.0
C_VACUUM_KM_MS = 299.792  # Speed of light in vacuum
C_FIBER_KM_MS = 200.0     # Approximate speed of light in glass fiber (~c / 1.5)

CITIES = {
    "Istanbul": (41.01, 28.98),
    "Frankfurt": (50.11, 8.68),
    "Tokyo": (35.68, 139.69),
    "Sydney": (-33.87, 151.21),
    "Los Angeles": (34.05, -118.24),
    "Taipei": (25.03, 121.57),
    "Doha": (25.29, 51.53),
}

CITY_PAIRS = [
    ("Istanbul - Frankfurt", "Istanbul", "Frankfurt"),
    ("Istanbul - Tokyo", "Istanbul", "Tokyo"),
    ("Sydney - Los Angeles", "Sydney", "Los Angeles"),
    ("Taipei - Doha", "Taipei", "Doha"),
]

# Representative terrestrial and submarine cable paths and chokepoints per city pair
FIBER_CORRIDORS = {
    "Istanbul - Frankfurt": {
        "corridor_name": "Bosphorus Subsea Crossing + Balkan-Central Europe Terrestrial Fiber",
        "cut_indices": [4],
        "cut_labels": ["Backbone Cut: Budapest Relay"],
        "globe_center": [46.0, 19.0],
        "points": [
            (41.01, 28.98, "Istanbul"),
            (41.08, 29.05, "Bosphorus Strait (Subsea Crossing)"),
            (42.70, 23.32, "Sofia (Terrestrial Relay)"),
            (44.82, 20.45, "Belgrade (Terrestrial Relay)"),
            (47.50, 19.04, "Budapest (Terrestrial Relay)"),
            (48.21, 16.37, "Vienna (Terrestrial Relay)"),
            (50.11, 8.68, "Frankfurt (DE-CIX Hub)"),
        ],
    },
    "Istanbul - Tokyo": {
        "corridor_name": "Marmara/Aegean + Suez + Red Sea (Bab el-Mandeb) + Indian Ocean + Malacca + East China Sea",
        "cut_indices": [8],
        "cut_labels": ["Subsea Cut: Bab el-Mandeb Strait"],
        "globe_center": [24.0, 78.0],
        "points": [
            (41.01, 28.98, "Istanbul"),
            (40.65, 27.60, "Sea of Marmara (Subsea)"),
            (40.15, 26.40, "Dardanelles Strait (Subsea)"),
            (39.00, 25.40, "Aegean Sea (Subsea)"),
            (34.80, 26.80, "East Mediterranean (Subsea)"),
            (31.20, 29.92, "Alexandria (Landing)"),
            (29.97, 32.55, "Suez Terrestrial Crossing"),
            (21.50, 38.00, "Red Sea (SEA-ME-WE Subsea)"),
            (12.60, 43.30, "Bab el-Mandeb Strait (Chokepoint)"),
            (13.00, 50.00, "Gulf of Aden (Subsea)"),
            (15.50, 62.00, "Arabian Sea (Subsea)"),
            (19.08, 72.88, "Mumbai (Landing)"),
            (12.00, 74.00, "Arabian Sea South (Subsea)"),
            (6.93, 79.86, "Colombo (Landing)"),
            (5.80, 92.00, "Indian Ocean (Subsea)"),
            (5.20, 99.50, "Malacca Strait (Subsea)"),
            (1.35, 103.82, "Singapore (Major Subsea Hub)"),
            (8.00, 109.50, "South China Sea (Subsea)"),
            (15.00, 113.50, "South China Sea Mid (Subsea)"),
            (22.32, 114.17, "Hong Kong (Landing)"),
            (21.50, 120.50, "Luzon Strait (Subsea)"),
            (28.00, 128.00, "East China Sea (Subsea)"),
            (34.97, 139.95, "Chikura, Japan (Landing)"),
            (35.68, 139.69, "Tokyo"),
        ],
    },
    "Sydney - Los Angeles": {
        "corridor_name": "Southern Cross Trans-Pacific Subsea Corridor (Tasman -> Fiji -> Mid-Pacific -> Hawaii -> LA)",
        "cut_indices": [4],
        "cut_labels": ["Subsea Cut: Middle of Pacific Ocean"],
        "globe_center": [0.0, -163.5],
        "points": [
            (-33.87, 151.21, "Sydney (Alexandria Landing)"),
            (-26.50, 165.00, "Tasman / Coral Sea (Subsea)"),
            (-18.14, 178.44, "Suva, Fiji (Subsea Relay)"),
            (-8.00, -172.00, "Equatorial Pacific (Subsea)"),
            (4.00, -165.00, "Middle of Pacific Ocean (Deep Subsea)"),
            (21.31, -157.86, "Oahu, Hawaii (Subsea Landing)"),
            (28.00, -138.00, "Northeast Pacific (Subsea)"),
            (33.86, -118.40, "Hermosa Beach (LA Landing)"),
            (34.05, -118.24, "Los Angeles"),
        ],
    },
    "Taipei - Doha": {
        "corridor_name": "Luzon -> South China Sea -> Malacca Strait -> Indian Ocean -> Arabian Sea -> Strait of Hormuz -> Doha",
        "cut_indices": [3, 12],
        "cut_labels": ["Subsea Cut #1: South China Sea", "Subsea Cut #2: Strait of Hormuz"],
        "globe_center": [17.0, 86.0],
        "points": [
            (25.03, 121.57, "Taipei (Toucheng Landing)"),
            (22.00, 121.00, "Luzon Strait (Seismic Zone)"),
            (18.50, 117.50, "Northern South China Sea (Subsea)"),
            (13.50, 113.50, "South China Sea (Chokepoint)"),
            (6.50, 108.00, "Southern South China Sea (Subsea)"),
            (1.35, 103.82, "Singapore (Major Subsea Hub)"),
            (5.20, 99.50, "Malacca Strait (Subsea)"),
            (5.80, 92.00, "Bay of Bengal South (Subsea)"),
            (6.93, 79.86, "Colombo (Landing)"),
            (12.50, 73.50, "Arabian Sea South (Subsea)"),
            (19.08, 72.88, "Mumbai (Landing)"),
            (23.60, 61.50, "Gulf of Oman (Subsea)"),
            (26.56, 56.25, "Strait of Hormuz (Chokepoint)"),
            (26.10, 53.50, "Persian Gulf (Subsea)"),
            (25.29, 51.53, "Doha (Landing)"),
        ],
    },
}

# Regional Starlink gateways (index 0 is the primary nearest gateway for the source city)
GROUND_STATIONS = {
    "Istanbul - Frankfurt": [
        {"name": "Starlink Gateway: Sofia/Plovdiv, Bulgaria", "lat": 42.15, "lon": 24.75, "role": "Nearest Regional Gateway to Istanbul (~374 km)"},
        {"name": "Starlink Gateway: Thessaloniki, Greece", "lat": 40.64, "lon": 22.94, "role": "Regional Balkan/Med Gateway"},
        {"name": "Starlink Gateway: Usingen (Frankfurt), Germany", "lat": 50.33, "lon": 8.53, "role": "European Core Gateway / PoP"},
    ],
    "Istanbul - Tokyo": [
        {"name": "Starlink Gateway: Sofia/Plovdiv, Bulgaria", "lat": 42.15, "lon": 24.75, "role": "Nearest Regional Gateway to Istanbul (~374 km)"},
        {"name": "Starlink Gateway: Thessaloniki, Greece", "lat": 40.64, "lon": 22.94, "role": "Regional Med Gateway"},
        {"name": "Starlink Gateway: Yamaguchi, Japan", "lat": 34.18, "lon": 131.47, "role": "Western Japan Gateway"},
        {"name": "Starlink Gateway: Ibaraki / Tokyo PoP, Japan", "lat": 36.34, "lon": 140.45, "role": "Tokyo Metro Gateway / PoP"},
    ],
    "Sydney - Los Angeles": [
        {"name": "Starlink Gateway: Boorowa / Sydney PoP, Australia", "lat": -34.44, "lon": 148.72, "role": "Nearest NSW Gateway to Sydney (~237 km)"},
        {"name": "Starlink Gateway: Oahu / Kapolei, Hawaii", "lat": 21.33, "lon": -158.08, "role": "Mid-Pacific Relay Gateway"},
        {"name": "Starlink Gateway: Hawthorne / Vernon PoP, Los Angeles", "lat": 33.92, "lon": -118.33, "role": "Southern California Core Gateway / PoP"},
    ],
    "Taipei - Doha": [
        {"name": "Starlink Gateway: Okinawa / Southern Japan", "lat": 26.33, "lon": 127.80, "role": "Nearest Regional Gateway to Taipei (~638 km)"},
        {"name": "Starlink Gateway: Clark / Luzon, Philippines", "lat": 15.18, "lon": 120.56, "role": "Regional Southeast Asia Gateway"},
        {"name": "Starlink Gateway: Doha / Qatar PoP", "lat": 25.20, "lon": 51.45, "role": "Persian Gulf Regional Gateway / PoP"},
    ],
}


def gmst_rad_vec(jd_ut1_arr):
    """Compute Greenwich Mean Sidereal Time (radians) for ECI-to-ECEF rotation."""
    t = (jd_ut1_arr - 2451545.0) / 36525.0
    deg = (
        280.46061837
        + 360.98564736629 * (jd_ut1_arr - 2451545.0)
        + 0.000387933 * (t ** 2)
        - (t ** 3) / 38710000.0
    ) % 360.0
    return np.radians(deg)


def geodetic_to_ecef(lat_deg, lon_deg, alt_km=0.0):
    r = EARTH_R_KM + alt_km
    lat, lon = math.radians(lat_deg), math.radians(lon_deg)
    return np.array([
        r * math.cos(lat) * math.cos(lon),
        r * math.cos(lat) * math.sin(lon),
        r * math.sin(lat),
    ])


def gc_km(p1, p2):
    """Haversine great-circle distance (km) between two (lat, lon) pairs."""
    lat1, lon1 = map(math.radians, p1)
    lat2, lon2 = map(math.radians, p2)
    a = (
        math.sin((lat2 - lat1) / 2.0) ** 2
        + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2.0) ** 2
    )
    return 2.0 * EARTH_R_KM * math.asin(min(1.0, math.sqrt(a)))


def corridor_km(points):
    return sum(gc_km(points[i][:2], points[i + 1][:2]) for i in range(len(points) - 1))


def fetch_ripe_probes(country="DE", limit=10):
    """Fetch active public Starlink (ASN 14593) and terrestrial probes from RIPE Atlas."""
    print(f"[1/5] Fetching RIPE Atlas Starlink and terrestrial probes in {country}...")
    sl_url = (
        f"https://atlas.ripe.net/api/v2/probes/?asn_v4=14593"
        f"&country_code={country}&status=1&is_public=true&page_size=30"
    )
    sl_res = requests.get(sl_url, headers=HEADERS, timeout=25).json().get("results", [])
    if len(sl_res) < 4:
        sl_url = "https://atlas.ripe.net/api/v2/probes/?asn_v4=14593&status=1&is_public=true&page_size=30"
        sl_res = requests.get(sl_url, headers=HEADERS, timeout=25).json().get("results", [])
        country = sl_res[0]["country_code"] if sl_res else "DE"

    sl_ids = [p["id"] for p in sl_res[:limit]]
    fib_url = f"https://atlas.ripe.net/api/v2/probes/?country_code={country}&status=1&is_public=true&page_size=50"
    fib_res = requests.get(fib_url, headers=HEADERS, timeout=25).json().get("results", [])
    fib_ids = [p["id"] for p in fib_res if p.get("asn_v4") not in (14593, None)][:limit]
    print(f"      Region: {country} | Starlink probes: {len(sl_ids)} | Terrestrial probes: {len(fib_ids)}")
    return country, sl_ids, fib_ids


def fetch_ripe_pings(probe_ids, hours=24, msm_id=1001):
    """Download archived ICMP ping results to K-root (MSM #1001) from RIPE Atlas."""
    stop_ts = int(time.time())
    for h in [hours, 12, 6]:
        try:
            start_ts = stop_ts - h * 3600
            ids_str = ",".join(str(i) for i in probe_ids)
            url = (
                f"https://atlas.ripe.net/api/v2/measurements/{msm_id}/results/"
                f"?start={start_ts}&stop={stop_ts}&probe_ids={ids_str}&format=json"
            )
            data = requests.get(url, headers=HEADERS, timeout=60).json()
            if isinstance(data, list) and len(data) > 0:
                rtts, sent_tot, rcvd_tot, per_probe = [], 0, 0, {}
                for row in data:
                    pid = row.get("prb_id")
                    sent_tot += row.get("sent", 0)
                    rcvd_tot += row.get("rcvd", 0)
                    avg = row.get("avg", -1)
                    ts = row.get("timestamp")
                    if avg is not None and avg > 0:
                        rtts.append(avg)
                        per_probe.setdefault(pid, []).append((ts, round(float(avg), 2)))
                if len(rtts) > 0:
                    loss_pct = (1.0 - rcvd_tot / sent_tot) * 100.0 if sent_tot > 0 else 0.0
                    return np.array(rtts), loss_pct, per_probe, h
        except Exception as exc:
            print(f"      Retrying RIPE Atlas with smaller window ({exc})...")
    raise RuntimeError("Failed to download RIPE Atlas measurements.")


def load_starlink_catalog():
    """Fetch active Starlink orbital elements (OMM JSON) from CelesTrak."""
    print("[3/5] Downloading Starlink orbital catalog from CelesTrak...")
    url = "https://celestrak.org/NORAD/elements/gp.php?GROUP=starlink&FORMAT=json"
    records = requests.get(url, headers=HEADERS, timeout=35).json()
    sats, names = [], []
    for rec in records:
        try:
            s = Satrec()
            omm.initialize(s, rec)
            sats.append(s)
            names.append(rec.get("OBJECT_NAME", "STARLINK"))
        except Exception:
            continue
    print(f"      Initialized {len(sats)} Starlink satellites.")
    return SatrecArray(sats), names


def propagate_batch(sat_array, base_dt, offset_minutes):
    """Propagate all satellites via SGP4 and convert ECI coordinates to ECEF and lat/lon."""
    jds, frs = [], []
    for m in offset_minutes:
        dt = datetime.fromtimestamp(base_dt.timestamp() + m * 60.0, tz=timezone.utc)
        jd, fr = jday(dt.year, dt.month, dt.day, dt.hour, dt.minute, dt.second + dt.microsecond / 1e6)
        jds.append(jd)
        frs.append(fr)
    jd_arr = np.array(jds, dtype=np.float64)
    fr_arr = np.array(frs, dtype=np.float64)

    err, r_eci, _ = sat_array.sgp4(jd_arr, fr_arr)
    r_norm = np.linalg.norm(r_eci, axis=2)
    alt_km = r_norm - EARTH_R_KM
    valid_mask = (
        np.all(err == 0, axis=1)
        & np.all(np.isfinite(r_eci), axis=(1, 2))
        & np.all((alt_km > 200.0) & (alt_km < 1200.0), axis=1)
    )
    r_eci = r_eci[valid_mask]
    valid_indices = np.where(valid_mask)[0]

    theta = gmst_rad_vec(jd_arr + fr_arr)
    c = np.cos(theta)[None, :]
    s = np.sin(theta)[None, :]
    x_ecef = c * r_eci[:, :, 0] + s * r_eci[:, :, 1]
    y_ecef = -s * r_eci[:, :, 0] + c * r_eci[:, :, 1]
    z_ecef = r_eci[:, :, 2]

    coords_ecef = np.stack([x_ecef, y_ecef, z_ecef], axis=2)
    rad = np.linalg.norm(coords_ecef, axis=2)
    lats = np.degrees(np.arcsin(np.clip(z_ecef / rad, -1.0, 1.0)))
    lons = np.degrees(np.arctan2(y_ecef, x_ecef))
    return coords_ecef, lats, lons, valid_indices


def extract_path(preds, dist_arr, src_idx, dst_candidates):
    best_dst, best_d = None, float("inf")
    for d_end, idx in dst_candidates:
        total = float(dist_arr[int(idx)]) + float(d_end)
        if np.isfinite(total) and total < best_d:
            best_d = total
            best_dst = (float(d_end), int(idx))
    if best_dst is None:
        return [src_idx, int(dst_candidates[0][1])], float(dst_candidates[0][0])

    d_end, node = best_dst
    path = []
    while node != -9999 and node != src_idx and len(path) < 200:
        path.append(node)
        node = int(preds[node])
    path.append(src_idx)
    path.reverse()
    return path, d_end


def route_one_timestamp(coords, city_ecef):
    """Compute local bent-pipe serving satellite and future V4 full-space laser path."""
    n = len(coords)
    tree = cKDTree(coords)

    # Future Starlink V4 optical backbone: long-reach (4,200 km) links, 6 links/node,
    # ~350 km VLEO access, 4.0 ms terminal overhead, 0.04 ms RTT optical switching/hop
    base_idx = np.linspace(0, n - 1, min(2400, n), dtype=int)
    near_city = []
    for c in CITIES:
        _, near_k = tree.query(city_ecef[c], k=3)
        near_city.extend(int(x) for x in near_k)
    v4_idx = np.unique(np.concatenate([base_idx, near_city]))
    v4_coords = coords[v4_idx]
    nv4 = len(v4_idx)
    tree4 = cKDTree(v4_coords)
    d4, i4 = tree4.query(v4_coords, k=30, distance_upper_bound=4200.0)
    pick4 = [1, 6, 12, 18, 24, 29]
    r4 = np.repeat(np.arange(nv4), len(pick4))
    c4 = i4[:, pick4].ravel()
    w4 = d4[:, pick4].ravel()
    val4 = (c4 < nv4) & np.isfinite(w4)
    w4_opt = w4[val4] + 40.0
    mat4 = csr_matrix(
        (np.concatenate([w4_opt, w4_opt]),
         (np.concatenate([r4[val4], c4[val4]]),
          np.concatenate([c4[val4], r4[val4]]))),
        shape=(nv4, nv4),
    )

    src_cities = sorted(set(s for _, s, _ in CITY_PAIRS))
    v4_dijk = {}
    for sc in src_cities:
        d_s4, i_s4 = tree4.query(city_ecef[sc], k=1)
        dist4, pred4 = dijkstra(mat4, directed=False, indices=int(i_s4), return_predecessors=True)
        v4_dijk[sc] = (float(d_s4), int(i_s4), dist4, pred4)

    out = {}
    for pair, src, dst in CITY_PAIRS:
        _, i_local = tree.query(city_ecef[src], k=1)

        d_s4, i_s4, dist4, pred4 = v4_dijk[src]
        d_d4_arr, i_d4_arr = tree4.query(city_ecef[dst], k=3)
        p4_loc, d_d4 = extract_path(pred4, dist4, i_s4, list(zip(d_d4_arr, i_d4_arr)))
        seg4 = sum(float(np.linalg.norm(v4_coords[p4_loc[k]] - v4_coords[p4_loc[k + 1]])) for k in range(len(p4_loc) - 1))
        km4 = float(max(350.0, d_s4 - 200.0) + seg4 + max(350.0, d_d4 - 200.0))
        rtt4 = 2.0 * (km4 / C_VACUUM_KM_MS) + 4.0 + len(p4_loc) * 0.04
        p4_glob = [int(v4_idx[k]) for k in p4_loc]

        out[pair] = {
            "local_sat": int(i_local),
            "v4_path": p4_glob,
            "v4_rtt_ms": round(rtt4, 2),
            "v4_hops": len(p4_loc),
        }
    return out


def plot_figures(sl_rtts, fib_rtts, sl_series, daily_summary, country, ripe_hours):
    """Save static matplotlib figures summarizing access, end-to-end RTT, bandwidth, and 24h stability."""
    plt.style.use("seaborn-v0_8-whitegrid")

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for arr, label, color in [
        (fib_rtts, "Normal Non-Starlink Terrestrial (RIPE Atlas)", "#0088cc"),
        (sl_rtts, "Current Starlink Access (RIPE ASN 14593)", "#ff9800"),
    ]:
        s = np.sort(arr)
        y = np.arange(1, len(s) + 1) / len(s)
        ax.plot(s, y, label=f"{label} (p50={np.median(s):.1f} ms)", linewidth=2.3, color=color)
    ax.set_xlim(0, min(140, float(np.percentile(sl_rtts, 99)) * 1.15))
    ax.set_xlabel("Round-Trip Time to K-Root (ms)")
    ax.set_ylabel("Cumulative Probability (CDF)")
    ax.set_title(f"Real Measured Local Access Latency ({ripe_hours}h, {country})")
    ax.legend()
    plt.tight_layout()
    plt.savefig("fig1_rtt_cdf.png", dpi=220)
    plt.close()

    pairs = list(daily_summary.keys())
    labels = [f"{p}\n(Cable: {int(daily_summary[p]['cable_km']):,} km)" for p in pairs]
    fib_vals = [daily_summary[p]["fiber_rtt_ms"] for p in pairs]
    cur_vals = [daily_summary[p]["current_bent_pipe_rtt_ms"] for p in pairs]
    v4_vals = [daily_summary[p]["future_v4_24h"]["mean_rtt_ms"] for p in pairs]

    x = np.arange(len(labels))
    w = 0.26
    fig, ax = plt.subplots(figsize=(9.2, 4.6))
    b1 = ax.bar(x - w, fib_vals, w, label="1. Normal Non-Starlink (Terrestrial & Sea Fiber)", color="#0088cc")
    b2 = ax.bar(x, cur_vals, w, label="2. Current Starlink (Dish -> Sat -> Gateway -> Sea Cable)", color="#ff9800")
    b3 = ax.bar(x + w, v4_vals, w, label="3. Hypothetical Starlink V4 (Full Space Laser, 24h Avg)", color="#9c27b0")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2.0, h + 3.0, f"{h:.1f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, max(cur_vals) * 1.18)
    ax.set_ylabel("End-to-End Round-Trip Time (ms)")
    ax.set_title("24-Hour Latency: Normal Fiber vs. Current Starlink vs. Hypothetical Starlink V4")
    ax.legend(loc="upper left", fontsize=8.5)
    plt.tight_layout()
    plt.savefig("fig2_latency_4pairs.png", dpi=220)
    plt.close()

    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    cats = [
        "Current Starlink\n(~100 Gbps/laser)",
        "Starlink V3\n(6x400G/sat)",
        "Starlink V4\n(10x10T lasers/sat)",
        "Modern Subsea Cable\n(MAREA / 2Africa)",
        "Scaled V4 Vision\n(100x10T/sat)",
    ]
    vals = [0.4, 2.4, 100.0, 300.0, 1000.0]
    cols = ["#ff9800", "#00b894", "#9c27b0", "#0088cc", "#d500f9"]
    bars = ax.bar(cats, vals, color=cols, width=0.52)
    ax.set_yscale("log")
    ax.set_ylim(0.15, 5500)
    ax.set_ylabel("Optical / Backbone Capacity Scale (Tbps, Log)")
    ax.set_title("Why Current Starlink Uses Ground Stations: Laser Capacity vs. Subsea Fiber")
    annots = ["~0.3-0.6 Tbps/sat\n(Gateway-reliant)", "2.4 Tbps/sat\n(V3 Interim)", "100 Tbps/sat\n(10x10 Tbps)", "~200-400 Tbps\n(Single Cable)", "~1,000 Tbps/sat\n(100x10 Tbps goal)"]
    for bar, txt in zip(bars, annots):
        ax.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height() * 1.25, txt, ha="center", va="bottom", fontsize=8.3, fontweight="bold")
    plt.tight_layout()
    plt.savefig("fig3_bandwidth_scale.png", dpi=220)
    plt.close()

    sl_vals = np.array([v for _, v in sl_series], dtype=float)
    pen_p50 = float(np.median(sl_rtts) - np.median(fib_rtts))
    idx48 = np.linspace(0, len(sl_vals) - 1, 48, dtype=int)
    pen48 = np.clip(sl_vals[idx48] - np.median(sl_vals) + pen_p50, 8.0, 95.0)
    hrs = np.linspace(0, 23.5, 48)

    fig, ax = plt.subplots(figsize=(8.6, 4.3))
    for pair, col in [("Istanbul - Tokyo", "#d62728"), ("Taipei - Doha", "#1f77b4")]:
        fib = daily_summary[pair]["fiber_rtt_ms"]
        ax.axhline(fib, color=col, linestyle=":", linewidth=1.6, label=f"1. Fiber: {pair} ({fib:.1f} ms)")
        ax.plot(hrs, fib + pen48, color=col, linestyle="-", linewidth=1.4, alpha=0.85, label=f"2. Current SL (GW+Cable): {pair}")
        ax.plot(hrs, daily_summary[pair]["future_v4_24h"]["series_ms"], color=col, linestyle="--", linewidth=2.1, label=f"3. Hypothetical V4: {pair}")
    ax.set_xlabel("Time Over 24 Hours (hours)")
    ax.set_ylabel("End-to-End RTT (ms)")
    ax.set_ylim(45, 315)
    ax.set_title("24-Hour Latency Stability: Continental Detour Routes")
    ax.legend(ncol=2, fontsize=7.8, loc="upper center", frameon=True, facecolor="white", framealpha=0.92)
    plt.tight_layout()
    plt.savefig("fig4_24h_stability.png", dpi=220)
    plt.close()


if __name__ == "__main__":
    city_ecef = {k: geodetic_to_ecef(*v) for k, v in CITIES.items()}

    country, sl_ids, fib_ids = fetch_ripe_probes(country="DE", limit=10)
    print("[2/5] Downloading RIPE Atlas pings (MSM #1001)...")
    sl_rtts, sl_loss, sl_pp, h_sl = fetch_ripe_pings(sl_ids, hours=24)
    fib_rtts, fib_loss, fib_pp, h_fb = fetch_ripe_pings(fib_ids, hours=24)
    ripe_hours = min(h_sl, h_fb)

    sat_array, sat_names = load_starlink_catalog()
    base_dt = datetime.now(timezone.utc)

    print("[4/5] Computing 24-hour orbital averages (48 snapshots)...")
    daily_offsets = [i * 30.0 for i in range(48)]
    d_coords, _, _, d_valid = propagate_batch(sat_array, base_dt, daily_offsets)
    active_sat_count = len(d_valid)
    print(f"      Active LEO Starlink satellites propagated: {active_sat_count}")

    daily_v4_rtts = {p: [] for p, _, _ in CITY_PAIRS}
    daily_v4_hops = {p: [] for p, _, _ in CITY_PAIRS}
    for t_idx in range(len(daily_offsets)):
        step_res = route_one_timestamp(d_coords[:, t_idx, :], city_ecef)
        for pair, info in step_res.items():
            daily_v4_rtts[pair].append(info["v4_rtt_ms"])
            daily_v4_hops[pair].append(info["v4_hops"])

    sl_access_penalty = max(0.0, float(np.median(sl_rtts) - np.median(fib_rtts)))
    daily_summary = {}
    for pair, src, dst in CITY_PAIRS:
        gc = gc_km(CITIES[src], CITIES[dst])
        ckm = corridor_km(FIBER_CORRIDORS[pair]["points"])
        fib_rtt = round(2.0 * (ckm * 1.08 / C_FIBER_KM_MS) + 10.0, 1)
        bent_rtt = round(fib_rtt + sl_access_penalty, 1)
        v_arr = np.array(daily_v4_rtts[pair])
        daily_summary[pair] = {
            "src": src,
            "dst": dst,
            "gc_km": round(gc, 1),
            "cable_km": round(ckm, 1),
            "fiber_rtt_ms": fib_rtt,
            "current_bent_pipe_rtt_ms": bent_rtt,
            "future_v4_24h": {
                "mean_rtt_ms": round(float(np.mean(v_arr)), 1),
                "p50_rtt_ms": round(float(np.median(v_arr)), 1),
                "p95_rtt_ms": round(float(np.percentile(v_arr, 95)), 1),
                "min_rtt_ms": round(float(np.min(v_arr)), 1),
                "max_rtt_ms": round(float(np.max(v_arr)), 1),
                "avg_hops": round(float(np.mean(daily_v4_hops[pair])), 1),
                "series_ms": [round(float(x), 1) for x in v_arr],
            },
        }

    print("[5/5] Generating 90-minute orbital animation frames...")
    anim_offsets = [i * 2.5 for i in range(36)]
    a_coords, a_lats, a_lons, a_valid = propagate_batch(sat_array, base_dt, anim_offsets)

    raw_frames = {p: [] for p, _, _ in CITY_PAIRS}
    used_local_sats = {p: set() for p, _, _ in CITY_PAIRS}
    used_v4_sats = {p: set() for p, _, _ in CITY_PAIRS}

    for t_idx in range(len(anim_offsets)):
        step_res = route_one_timestamp(a_coords[:, t_idx, :], city_ecef)
        for pair, info in step_res.items():
            used_local_sats[pair].add(info["local_sat"])
            used_v4_sats[pair].update(info["v4_path"])
            raw_frames[pair].append(info)

    animations = {}
    for pair, src, dst in CITY_PAIRS:
        src_pt = CITIES[src]
        dst_pt = CITIES[dst]
        gw = GROUND_STATIONS[pair][0]
        local_list = sorted(used_local_sats[pair])
        v4_list = sorted(used_v4_sats[pair])

        frames_out = []
        for t_idx, info in enumerate(raw_frames[pair]):
            ls = info["local_sat"]
            p4 = info["v4_path"]
            frames_out.append({
                "min": anim_offsets[t_idx],
                "v4_rtt": info["v4_rtt_ms"],
                "v4_hops": info["v4_hops"],
                "local_sat_lat": [round(float(a_lats[s, t_idx]), 2) for s in local_list],
                "local_sat_lon": [round(float(a_lons[s, t_idx]), 2) for s in local_list],
                "beam_lat": [src_pt[0], round(float(a_lats[ls, t_idx]), 2), gw["lat"]],
                "beam_lon": [src_pt[1], round(float(a_lons[ls, t_idx]), 2), gw["lon"]],
                "v4_sat_lat": [round(float(a_lats[s, t_idx]), 2) for s in v4_list],
                "v4_sat_lon": [round(float(a_lons[s, t_idx]), 2) for s in v4_list],
                "v4_path_lat": [src_pt[0]] + [round(float(a_lats[s, t_idx]), 2) for s in p4] + [dst_pt[0]],
                "v4_path_lon": [src_pt[1]] + [round(float(a_lons[s, t_idx]), 2) for s in p4] + [dst_pt[1]],
            })

        animations[pair] = {
            "unique_local_sats": len(local_list),
            "unique_v4_sats": len(v4_list),
            "frames": frames_out,
        }

    sl_series_best = max(sl_pp.values(), key=len)
    fib_series_best = max(fib_pp.values(), key=len)
    plot_figures(sl_rtts, fib_rtts, sl_series_best, daily_summary, country, ripe_hours)

    payload = {
        "generated_utc": base_dt.isoformat(),
        "country": country,
        "ripe_hours": ripe_hours,
        "active_starlink_sats": active_sat_count,
        "starlink_ripe_stats": {
            "samples": int(len(sl_rtts)),
            "p50_ms": round(float(np.percentile(sl_rtts, 50)), 2),
            "p95_ms": round(float(np.percentile(sl_rtts, 95)), 2),
            "p99_ms": round(float(np.percentile(sl_rtts, 99)), 2),
            "std_ms": round(float(np.std(sl_rtts)), 2),
            "loss_pct": round(sl_loss, 2),
        },
        "fiber_ripe_stats": {
            "samples": int(len(fib_rtts)),
            "p50_ms": round(float(np.percentile(fib_rtts, 50)), 2),
            "p95_ms": round(float(np.percentile(fib_rtts, 95)), 2),
            "p99_ms": round(float(np.percentile(fib_rtts, 99)), 2),
            "std_ms": round(float(np.std(fib_rtts)), 2),
            "loss_pct": round(fib_loss, 2),
        },
        "sl_series": sl_series_best,
        "fib_series": fib_series_best,
        "corridors": FIBER_CORRIDORS,
        "ground_stations": GROUND_STATIONS,
        "daily_summary": daily_summary,
        "animations": animations,
    }

    with open("experiment_cache.json", "w", encoding="utf-8") as f:
        json.dump(payload, f)

    print("\n=== 24-HOUR RESULTS SUMMARY (4 CITY PAIRS) ===")
    print(f"Active Starlink Satellites: {active_sat_count} | RIPE Window: {ripe_hours}h ({country})")
    print("RIPE Starlink:", payload["starlink_ripe_stats"])
    print("RIPE Fiber   :", payload["fiber_ripe_stats"])
    for pair, info in daily_summary.items():
        v = info["future_v4_24h"]
        u_loc = animations[pair]["unique_local_sats"]
        u_v4 = animations[pair]["unique_v4_sats"]
        print(
            f"  {pair:21s} | 1.Fiber: {info['fiber_rtt_ms']:5.1f} ms ({int(info['cable_km']):5d} km) "
            f"| 2.Current SL (GW+Cable): {info['current_bent_pipe_rtt_ms']:5.1f} ms ({u_loc} local sats) "
            f"| 3.Future V4 (24h): {v['mean_rtt_ms']:5.1f} ms ({v['avg_hops']:4.1f} hops, {u_v4} anim sats)"
        )
    print("\nSaved: experiment_cache.json, fig1_rtt_cdf.png, fig2_latency_4pairs.png, fig3_bandwidth_scale.png, fig4_24h_stability.png")
