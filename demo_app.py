import json
import numpy as np
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Fiber vs. Current Starlink vs. Future Starlink V4", layout="wide")


@st.cache_data
def load_data():
    with open("experiment_cache.json", "r", encoding="utf-8") as f:
        return json.load(f)


data = load_data()
sl_ripe = data["starlink_ripe_stats"]
fb_ripe = data["fiber_ripe_stats"]
corridors = data["corridors"]
ground_stations = data["ground_stations"]
daily = data["daily_summary"]
animations = data["animations"]
pairs = list(daily.keys())

# Center measured RIPE Atlas jitter trace on the 10-probe median Starlink access penalty
sl_vals = np.array([v for _, v in data["sl_series"]], dtype=float)
access_pen_p50 = sl_ripe["p50_ms"] - fb_ripe["p50_ms"]
idx48 = np.linspace(0, len(sl_vals) - 1, 48, dtype=int)
centered_pen_48 = np.clip(sl_vals[idx48] - np.median(sl_vals) + access_pen_p50, 8.0, 95.0)

st.title("Normal Fiber vs. Current Starlink vs. Future Starlink V4")
st.caption(
    f"CMP4503 Advanced Computer Networks — Matin Rahimi (2286362) | "
    f"CelesTrak Shell: {data['active_starlink_sats']:,} Active Satellites | "
    f"RIPE Atlas: {data['ripe_hours']}h ({data['country']})"
)

# Sidebar controls
st.sidebar.header("Simulation Controls")
selected_pair = st.sidebar.selectbox("Select City Pair", pairs, index=1)

st.sidebar.subheader("Visible Alternatives on Map")
show_fiber = st.sidebar.checkbox("1. Normal Non-Starlink Fiber / Sea Cable", value=True)
include_cur = st.sidebar.checkbox("2. Current Starlink (Gateway + Sea Cable)", value=True)
include_v4 = st.sidebar.checkbox("3. Hypothetical Starlink V4 (Full Space)", value=True)

projection = st.sidebar.radio("Map Projection", ["3D Globe (Orthographic)", "2D World Map"])
show_gateways = st.sidebar.checkbox("Show Starlink Ground Stations (Gateways)", value=True)
fiber_cut = st.sidebar.toggle(
    "Simulate Subsea / Backbone Cable Cut",
    value=False,
    help="Simulates chokepoint outages (geopolitics, sabotage, earthquakes, anchors, or marine faults).",
)

info = daily[selected_pair]
v4_24 = info["future_v4_24h"]
anim = animations[selected_pair]
frames_data = anim["frames"]
corridor = corridors[selected_pair]
gws = ground_stations[selected_pair]
nearest_gw = gws[0]
cut_indices = corridor["cut_indices"]
cut_labels = corridor["cut_labels"]
cut_summary = " + ".join(cut_labels)

# Summary metrics
c1, c2, c3, c4 = st.columns(4)
if fiber_cut:
    c1.metric("1. Normal Non-Starlink Fiber", "SEVERED", delta=cut_summary, delta_color="inverse")
    c2.metric("2. Current Starlink Today", "DISRUPTED", delta="Relies on Ground Station + Sea Cable", delta_color="inverse")
else:
    c1.metric(
        "1. Normal Non-Starlink Fiber",
        f"{info['fiber_rtt_ms']:.1f} ms",
        delta=f"Cable: {int(info['cable_km']):,} km ({info['cable_km']/info['gc_km']:.2f}x direct)",
        delta_color="off",
    )
    c2.metric(
        "2. Current Starlink (Gateway + Cable)",
        f"{info['current_bent_pipe_rtt_ms']:.1f} ms",
        delta=f"+{access_pen_p50:.1f} ms vs. fiber (p50 access)",
        delta_color="inverse",
    )

v4_vs_cur = v4_24["mean_rtt_ms"] - info["current_bent_pipe_rtt_ms"]
c3.metric(
    "3. Hypothetical Starlink V4 (Space-Only)",
    f"{v4_24['mean_rtt_ms']:.1f} ms",
    delta="Operational (Bypasses Cut Cable)" if fiber_cut else f"{v4_vs_cur:+.1f} ms vs. Current SL ({v4_24['avg_hops']} hops)",
    delta_color="normal" if fiber_cut else "inverse",
)

c4.metric(
    "Animated Participating Satellites",
    f"{anim['unique_local_sats']} (Cur) / {anim['unique_v4_sats']} (V4)",
    delta="Only sats used by this city pair",
    delta_color="off",
)

tab1, tab2, tab3, tab4 = st.tabs([
    "Animated 3D Orbit & Cable Map",
    "24-Hour Latency Comparison",
    "Bandwidth & Backbone Capacity",
    "Real RIPE Atlas Measurements",
])

# Tab 1: Interactive 3D orbital animation and subsea cable map
with tab1:
    st.caption(
        "Use the left sidebar checkboxes to hide or unhide any of the 3 systems. Press **Play Orbit** to animate "
        "**Current Starlink (amber)** bouncing to its nearest Ground Station and **Hypothetical Future V4 (purple)** routing 100% through space."
    )

    f0 = frames_data[0]
    src_name = info["src"]
    dst_name = info["dst"]
    cable_pts = corridor["points"]
    src_pt = (cable_pts[0][0], cable_pts[0][1])
    dst_pt = (cable_pts[-1][0], cable_pts[-1][1])

    cable_lats = [p[0] for p in cable_pts]
    cable_lons = [p[1] for p in cable_pts]
    cable_names = [p[2] for p in cable_pts]

    gw_cable_lat = [nearest_gw["lat"]] + cable_lats[2:]
    gw_cable_lon = [nearest_gw["lon"]] + cable_lons[2:]
    mid_lat, mid_lon = corridor["globe_center"]

    fig = go.Figure()

    # 1. Subsea and terrestrial fiber route
    if show_fiber:
        if fiber_cut:
            fig.add_trace(
                go.Scattergeo(
                    lat=cable_lats,
                    lon=cable_lons,
                    mode="lines+markers",
                    line=dict(width=3.2, color="#ff4b4b", dash="dot"),
                    marker=dict(size=4.5, color="#ff8080"),
                    text=cable_names,
                    hovertemplate="%{text} (DISRUPTED)<extra></extra>",
                    name="1. Normal Fiber / Sea Cable (SEVERED)",
                )
            )
            fig.add_trace(
                go.Scattergeo(
                    lat=[cable_lats[i] for i in cut_indices],
                    lon=[cable_lons[i] for i in cut_indices],
                    mode="markers+text",
                    marker=dict(size=15, color="#ff1744", symbol="x", line=dict(width=2, color="white")),
                    text=[f"CUT: {cable_names[i]}" for i in cut_indices],
                    textposition="bottom center",
                    textfont=dict(size=12, color="#ff6666"),
                    name=cut_summary,
                )
            )
        else:
            fig.add_trace(
                go.Scattergeo(
                    lat=cable_lats,
                    lon=cable_lons,
                    mode="lines+markers",
                    line=dict(width=3.5, color="#00bfff"),
                    marker=dict(size=4.8, color="#66d9ff"),
                    text=cable_names,
                    hovertemplate="Cable Segment: %{text}<extra></extra>",
                    name=f"1. Normal Fiber / Sea Cable (~{int(info['cable_km']):,} km)",
                )
            )

    # 2. Current Starlink backhaul segment (Gateway -> Sea Cable)
    if include_cur:
        fig.add_trace(
            go.Scattergeo(
                lat=gw_cable_lat,
                lon=gw_cable_lon,
                mode="lines",
                line=dict(width=2.4, color="#ff5252" if fiber_cut else "#ffab40", dash="dash"),
                name="2. Current SL Backhaul (Gateway -> Sea Cable)" + (" [DISRUPTED]" if fiber_cut else ""),
                hoverinfo="skip",
            )
        )
        # Show cutoff X markers even if Normal Fiber is hidden while Current Starlink is shown
        if fiber_cut and not show_fiber:
            fig.add_trace(
                go.Scattergeo(
                    lat=[cable_lats[i] for i in cut_indices],
                    lon=[cable_lons[i] for i in cut_indices],
                    mode="markers+text",
                    marker=dict(size=15, color="#ff1744", symbol="x", line=dict(width=2, color="white")),
                    text=[f"CUT: {cable_names[i]}" for i in cut_indices],
                    textposition="bottom center",
                    textfont=dict(size=12, color="#ff6666"),
                    name=cut_summary,
                )
            )

    if show_gateways:
        fig.add_trace(
            go.Scattergeo(
                lat=[g["lat"] for g in gws],
                lon=[g["lon"] for g in gws],
                mode="markers",
                marker=dict(size=9.5, color="#ff9800", symbol="diamond", line=dict(width=1.3, color="white")),
                text=[f"{g['name']}<br>{g['role']}" for g in gws],
                hovertemplate="%{text}<extra></extra>",
                name="Starlink Ground Stations (Gateways)",
            )
        )

    fig.add_trace(
        go.Scattergeo(
            lat=[src_pt[0], dst_pt[0]],
            lon=[src_pt[1], dst_pt[1]],
            mode="markers+text",
            marker=dict(size=12, color="#ffd54f", symbol="star"),
            text=[src_name, dst_name],
            textposition="top center",
            textfont=dict(size=13, color="white"),
            name="Endpoints",
        )
    )

    # Dynamic satellite and laser-link traces updated across frames
    dyn_trace_indices = []
    if include_cur:
        dyn_trace_indices.append(len(fig.data))
        fig.add_trace(
            go.Scattergeo(
                lat=f0["local_sat_lat"],
                lon=f0["local_sat_lon"],
                mode="markers",
                marker=dict(size=4.2, color="#ffcc80", opacity=0.65),
                name=f"2. Current SL Local Serving Sats ({anim['unique_local_sats']})",
                hoverinfo="skip",
            )
        )
        dyn_trace_indices.append(len(fig.data))
        fig.add_trace(
            go.Scattergeo(
                lat=f0["beam_lat"],
                lon=f0["beam_lon"],
                mode="lines+markers",
                line=dict(width=3.8, color="#ff9800"),
                marker=dict(size=7.5, color="#ffd180"),
                name="2. Current SL Radio Hop (Dish -> Sat -> Gateway)",
            )
        )

    if include_v4:
        dyn_trace_indices.append(len(fig.data))
        fig.add_trace(
            go.Scattergeo(
                lat=f0["v4_sat_lat"],
                lon=f0["v4_sat_lon"],
                mode="markers",
                marker=dict(size=3.4, color="#ce93d8", opacity=0.55),
                name=f"3. Hypothetical V4 Participating Sats ({anim['unique_v4_sats']})",
                hoverinfo="skip",
            )
        )
        dyn_trace_indices.append(len(fig.data))
        fig.add_trace(
            go.Scattergeo(
                lat=f0["v4_path_lat"],
                lon=f0["v4_path_lon"],
                mode="lines+markers",
                line=dict(width=3.8, color="#e040fb"),
                marker=dict(size=6.5, color="#ea80fc"),
                name="3. Hypothetical V4 Full-Space Laser Path",
            )
        )

    plotly_frames = []
    slider_steps = []
    if dyn_trace_indices:
        for idx_f, fr in enumerate(frames_data):
            frame_name = f"t{idx_f}"
            frame_traces = []
            if include_cur:
                frame_traces.append(go.Scattergeo(lat=fr["local_sat_lat"], lon=fr["local_sat_lon"]))
                frame_traces.append(go.Scattergeo(lat=fr["beam_lat"], lon=fr["beam_lon"]))
            if include_v4:
                frame_traces.append(go.Scattergeo(lat=fr["v4_sat_lat"], lon=fr["v4_sat_lon"]))
                frame_traces.append(go.Scattergeo(lat=fr["v4_path_lat"], lon=fr["v4_path_lon"]))

            cur_status = "DISRUPTED (Cable Cut)" if fiber_cut else f"{info['current_bent_pipe_rtt_ms']:.1f} ms (Gateway + Cable)"
            title_text = (
                f"Orbit t = +{fr['min']:.1f} min  |  "
                f"Current SL: {cur_status}  |  "
                f"Future V4: {fr['v4_rtt']:.1f} ms ({fr['v4_hops']} space hops)"
            )
            plotly_frames.append(
                go.Frame(
                    data=frame_traces,
                    traces=dyn_trace_indices,
                    name=frame_name,
                    layout=go.Layout(title_text=title_text),
                )
            )
            slider_steps.append(
                dict(
                    method="animate",
                    label=f"{int(fr['min'])}m",
                    args=[[frame_name], dict(mode="immediate", frame=dict(duration=220, redraw=True), transition=dict(duration=0))],
                )
            )
        fig.frames = plotly_frames

    proj_type = "orthographic" if projection.startswith("3D") else "natural earth"
    fig.update_geos(
        projection_type=proj_type,
        projection_rotation=dict(lon=mid_lon, lat=mid_lat),
        showcountries=True,
        countrycolor="#444444",
        showland=True,
        landcolor="#1e222b",
        showocean=True,
        oceancolor="#0b1320",
        showcoastlines=True,
        coastlinecolor="#3b4a62",
        bgcolor="#0e1117",
    )
    init_cur = "DISRUPTED (Cable Cut)" if fiber_cut else f"{info['current_bent_pipe_rtt_ms']:.1f} ms (Gateway + Cable)"
    layout_kwargs = dict(
        title=dict(
            text=(
                f"Orbit t = +0.0 min  |  "
                f"Current SL: {init_cur}  |  "
                f"Future V4: {f0['v4_rtt']:.1f} ms ({f0['v4_hops']} space hops)"
            ),
            font=dict(size=13.5, color="#f0f4f8"),
            x=0.5,
        ),
        height=610,
        margin=dict(l=0, r=0, t=42, b=10),
        paper_bgcolor="#0e1117",
        font=dict(color="white"),
        legend=dict(orientation="h", yanchor="top", y=-0.02, xanchor="center", x=0.5),
    )
    if dyn_trace_indices:
        layout_kwargs["updatemenus"] = [
            dict(
                type="buttons",
                direction="left",
                x=0.02,
                y=1.06,
                showactive=False,
                bgcolor="#1f2937",
                font=dict(color="white"),
                buttons=[
                    dict(
                        label="Play Orbit",
                        method="animate",
                        args=[None, dict(frame=dict(duration=260, redraw=True), fromcurrent=True, transition=dict(duration=0))],
                    ),
                    dict(
                        label="Pause",
                        method="animate",
                        args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate", transition=dict(duration=0))],
                    ),
                ],
            )
        ]
        layout_kwargs["sliders"] = [
            dict(
                active=0,
                y=-0.12,
                x=0.05,
                len=0.90,
                currentvalue=dict(prefix="Orbital Time: ", font=dict(color="white")),
                font=dict(color="white"),
                steps=slider_steps,
            )
        ]
    fig.update_layout(**layout_kwargs)
    st.plotly_chart(fig, use_container_width=True)
    st.caption(
        f"Active Cable Corridor: **{corridor['corridor_name']}** | "
        f"Simulated Chokepoint(s): **{cut_summary}** | "
        f"Primary Regional Gateway: **{nearest_gw['name']}**."
    )

# Tab 2: 24-hour latency comparisons
with tab2:
    col1, col2 = st.columns([1.2, 1.0])
    with col1:
        labels = [f"{p}<br>(Cable: {int(daily[p]['cable_km']):,} km)" for p in pairs]
        fib_vals = [daily[p]["fiber_rtt_ms"] for p in pairs]
        bent_vals = [daily[p]["current_bent_pipe_rtt_ms"] for p in pairs]
        v4_vals = [daily[p]["future_v4_24h"]["mean_rtt_ms"] for p in pairs]

        fig_bar = go.Figure()
        fig_bar.add_trace(go.Bar(name="1. Normal Non-Starlink Fiber", x=labels, y=fib_vals, marker_color="#00bfff"))
        fig_bar.add_trace(go.Bar(name="2. Current Starlink (Gateway + Sea Cable)", x=labels, y=bent_vals, marker_color="#ff9800"))
        fig_bar.add_trace(go.Bar(name="3. Hypothetical Starlink V4 (Space-Only, 24h Avg)", x=labels, y=v4_vals, marker_color="#e040fb"))
        fig_bar.update_layout(
            barmode="group",
            title="End-to-End RTT Across All 4 City Pairs",
            yaxis_title="Round-Trip Time (ms)",
            height=430,
            legend=dict(orientation="h", y=1.18),
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    with col2:
        hrs = [i * 0.5 for i in range(48)]
        bent_series = [round(info["fiber_rtt_ms"] + float(p), 1) for p in centered_pen_48]
        fig_24 = go.Figure()
        fig_24.add_trace(
            go.Scatter(
                x=hrs,
                y=[info["fiber_rtt_ms"]] * len(hrs),
                mode="lines",
                name="1. Normal Fiber (Static)",
                line=dict(color="#00bfff", dash="dash", width=2),
            )
        )
        fig_24.add_trace(
            go.Scatter(
                x=hrs,
                y=bent_series,
                mode="lines+markers",
                name="2. Current Starlink (Gateway + Cable + Real RIPE Jitter)",
                line=dict(color="#ff9800", width=2),
            )
        )
        fig_24.add_trace(
            go.Scatter(
                x=hrs,
                y=v4_24["series_ms"],
                mode="lines+markers",
                name="3. Hypothetical V4 (24h Space-Only)",
                line=dict(color="#e040fb", width=2.2),
            )
        )
        fig_24.update_layout(
            title=f"24-Hour Variation: {selected_pair}",
            xaxis_title="Time Over 24 Hours (hours)",
            yaxis_title="RTT (ms)",
            height=430,
            legend=dict(orientation="h", y=1.18),
        )
        st.plotly_chart(fig_24, use_container_width=True)

    st.subheader("24-Hour Averaged Summary Table (All 4 City Pairs)")
    rows = []
    for p in pairs:
        d = daily[p]
        v = d["future_v4_24h"]
        vs_fib_pct = ((v["mean_rtt_ms"] - d["fiber_rtt_ms"]) / d["fiber_rtt_ms"]) * 100.0
        vs_cur_pct = ((v["mean_rtt_ms"] - d["current_bent_pipe_rtt_ms"]) / d["current_bent_pipe_rtt_ms"]) * 100.0
        rows.append({
            "City Pair": p,
            "Cable vs. Direct": f"{int(d['cable_km']):,} km ({d['cable_km']/d['gc_km']:.2f}x)",
            "1. Normal Fiber": f"{d['fiber_rtt_ms']:.1f} ms",
            "2. Current Starlink (GW+Cable)": f"{d['current_bent_pipe_rtt_ms']:.1f} ms",
            "3. Hypothetical V4 (24h Mean / p95)": f"{v['mean_rtt_ms']:.1f} / {v['p95_rtt_ms']:.1f} ms ({v['avg_hops']} hops)",
            "V4 vs. Fiber / Cur SL": f"{vs_fib_pct:.1f}% / {vs_cur_pct:.1f}%",
            "Chokepoint(s)": " & ".join(corridors[p]["cut_labels"]),
        })
    st.table(rows)

# Tab 3: Bandwidth and backbone capacity comparison
with tab3:
    st.subheader("Current Starlink Bandwidth vs. Subsea Backbone Bandwidth vs. Future Starlink V4")
    st.write(
        "Today's Starlink satellites route land-based traffic to the closest ground station because their current optical links "
        "(**~100–200 Gbps/laser**, ~0.3–0.6 Tbps/sat) cannot yet replace modern submarine backbone cables (**~200–400 Tbps per cable**). "
        "At the Nov 2026 Baron Investment Conference and in Nov–Dec 2026 X posts, Elon Musk outlined **Starlink V3** (~350 km altitude, <20 ms local latency, 6x400 Gbps lasers) "
        "followed by **Starlink V4** targeting **10 Tbps per laser** (100x faster than current ~100 Gbps links) across **10 lasers/sat (100 Tbps/sat)** "
        "and potentially scaling toward **~100 lasers/sat (~1,000 Tbps/sat) across >100,000 satellites** to rival undersea cables—offering lower latency and resilient bypass during geopolitics, sabotage, earthquakes, anchors, or marine faults."
    )

    col_b1, col_b2 = st.columns([1.1, 1.25])
    with col_b1:
        fig_cap = go.Figure()
        fig_cap.add_trace(
            go.Bar(
                x=[
                    "Current Starlink\n(~100G/laser)",
                    "Starlink V3\n(6x400G/sat)",
                    "Future V4 Base\n(10x10T/sat)",
                    "Modern Subsea Cable\n(MAREA / 2Africa)",
                    "Scaled V4 Vision\n(100x10T/sat)",
                ],
                y=[0.4, 2.4, 100.0, 300.0, 1000.0],
                marker_color=["#ff9800", "#00b894", "#ba68c8", "#00bfff", "#e040fb"],
                text=["~0.3-0.6 Tbps/sat", "2.4 Tbps/sat", "100 Tbps/sat", "~200-400 Tbps", "~1,000 Tbps/sat"],
                textposition="outside",
            )
        )
        fig_cap.update_layout(
            title="Optical / Backbone Bandwidth Scale (Log Scale, Tbps)",
            yaxis_type="log",
            yaxis_title="Capacity Scale (Tbps, log)",
            yaxis_range=[-0.6, 3.6],
            height=430,
        )
        st.plotly_chart(fig_cap, use_container_width=True)

    with col_b2:
        st.table({
            "Dimension": [
                "Routing Architecture",
                "Backbone / Optical Bandwidth",
                "Outage Risks",
                "Continental Detour Penalty",
                "Future Access & Spectrum",
            ],
            "1. Normal Fiber Backbone": [
                "Terrestrial & seabed glass cables",
                "~200-400 Tbps per modern cable",
                "Vulnerable to politics, sabotage, anchors, earthquakes, shark bites",
                "High (up to 1.95x on Istanbul-Tokyo)",
                "Fixed indoor building drops",
            ],
            "2. Current Starlink (Today)": [
                "Dish -> Sat -> Nearest Ground Station -> Sea Cable",
                "~100-200 Gbps/laser (~0.3-0.6 Tbps/sat); relies on ground stations & sea cables",
                "Still disrupted when downstream sea cables are cut",
                "Same sea-cable detour + ~14.6 ms radio/gateway overhead",
                "Open-sky dish; early Direct-to-Cell",
            ],
            "3. Hypothetical Starlink V4": [
                "Full end-to-end laser mesh in space vacuum",
                "V4: 10 Tbps/laser x 10 lasers (100 Tbps/sat), scaling toward ~100 lasers/sat & >100k sats",
                "Resilient alternate path bypassing maritime chokepoints",
                "Eliminated (direct geodesic vacuum routing)",
                "Mid/low-band spectrum deals for better indoor/mobile reach",
            ],
        })

# Tab 4: Empirical RIPE Atlas ping trace
with tab4:
    col_a, col_b = st.columns([2, 1])
    with col_a:
        sl_s = data["sl_series"]
        fb_s = data["fib_series"]
        t0 = min(sl_s[0][0], fb_s[0][0])

        fig_ts = go.Figure()
        fig_ts.add_trace(
            go.Scatter(
                x=[(t - t0) / 3600.0 for t, _ in sl_s],
                y=[v for _, v in sl_s],
                mode="lines",
                name="Real Starlink Dish (RIPE ASN 14593)",
                line=dict(color="#ff9800", width=1.6),
            )
        )
        fig_ts.add_trace(
            go.Scatter(
                x=[(t - t0) / 3600.0 for t, _ in fb_s],
                y=[v for _, v in fb_s],
                mode="lines",
                name="Real Terrestrial Fiber Probe",
                line=dict(color="#00bfff", width=1.6),
            )
        )
        fig_ts.update_layout(
            title=f"Real {data['ripe_hours']}-Hour Ping Trace to K-Root (RIPE Atlas MSM #1001, {data['country']})",
            xaxis_title="Elapsed Time (hours)",
            yaxis_title="Round-Trip Time (ms)",
            height=430,
            legend=dict(orientation="h", y=1.08),
        )
        st.plotly_chart(fig_ts, use_container_width=True)

    with col_b:
        st.subheader(f"Real Local Access ({data['ripe_hours']}h)")
        st.table({
            "Metric": ["Samples", "Median (p50)", "p95 RTT", "p99 RTT", "Std Dev", "Packet Loss"],
            "Current Starlink": [
                sl_ripe["samples"], f"{sl_ripe['p50_ms']} ms", f"{sl_ripe['p95_ms']} ms",
                f"{sl_ripe['p99_ms']} ms", f"{sl_ripe['std_ms']} ms", f"{sl_ripe['loss_pct']}%",
            ],
            "Non-Starlink Terrestrial": [
                fb_ripe["samples"], f"{fb_ripe['p50_ms']} ms", f"{fb_ripe['p95_ms']} ms",
                f"{fb_ripe['p99_ms']} ms", f"{fb_ripe['std_ms']} ms", f"{fb_ripe['loss_pct']}%",
            ],
        })