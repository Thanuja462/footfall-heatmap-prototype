"""Web dashboard for the footfall density & congestion prototype.

Run:  streamlit run app.py
Upload a CCTV clip (or use the bundled low-quality sample), press Analyse,
and view the top-view heatmap, congestion levels and hotspot table.
"""
import json
import os
import tempfile

import pandas as pd
import streamlit as st

from footfall.pipeline import run
from footfall.density import FRUIN_LOS

st.set_page_config(page_title="Footfall Density & Congestion Heatmapping", layout="wide")
st.title("Footfall Density & Congestion Heatmapping")
st.caption("Low-quality CCTV → enhanced frames → people tracking → self-calibrated depth → top-view density map")

with st.sidebar:
    st.header("Input")
    up = st.file_uploader("CCTV video", type=["mp4", "avi", "mov", "mkv"])
    use_sample = st.checkbox("Use bundled low-quality sample", value=up is None)
    st.header("Settings")
    conf = st.slider("Detection confidence", 0.10, 0.60, 0.25, 0.05)
    hfov = st.slider("Camera field of view (deg)", 40, 110, 60, 5,
                     help="Only affects the depth scale. Typical CCTV: 60-90.")
    max_frames = st.number_input("Max frames (0 = all)", 0, 100000, 0, 50)
    homog = st.file_uploader("Optional manual calibration JSON", type=["json"])
    go = st.button("Analyse", type="primary")

with st.expander("Congestion scale used (Fruin pedestrian Level of Service)"):
    prev = 0.0
    st.table(pd.DataFrame([{"LOS": c, "Density (persons/m²)": f"{prev:.2f} – {ub:.2f}" if ub != float("inf") else f"> {prev:.2f}",
                            "Meaning": lab} for (c, ub, lab), prev in
                           zip(FRUIN_LOS, [0.0] + [u for _, u, _ in FRUIN_LOS[:-1]])]))

if go:
    if up is not None and not use_sample:
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(up.name)[1])
        tmp.write(up.read()); tmp.close(); video = tmp.name
    else:
        video = "samples/lowq_cse_dept.mp4"
    hpath = None
    if homog is not None:
        hpath = os.path.join(tempfile.gettempdir(), "homography.json")
        open(hpath, "wb").write(homog.read())
    out = tempfile.mkdtemp(prefix="footfall_")
    bar = st.progress(0.0, "Starting…")
    summary = run(video, out, conf=conf, hfov_deg=hfov, max_frames=max_frames or None,
                  homography_json=hpath, progress=lambda p, m: bar.progress(min(p, 1.0), m))
    st.session_state["out"], st.session_state["summary"] = out, summary

if "summary" in st.session_state:
    s, out = st.session_state["summary"], st.session_state["out"]
    c = st.columns(5)
    c[0].metric("Unique footfall", s["unique_footfall"])
    c[1].metric("Avg in view", s["avg_people_in_view"])
    c[2].metric("Max in view", s["max_people_in_view"])
    c[3].metric("Peak density", f'{s["peak_kernel_density_p_m2"]:.2f} p/m²')
    worst = max((k for k, v in s["los_frame_share"].items() if v > 0), default="A")
    c[4].metric("Worst congestion", f"LOS {worst}")

    t1, t2, t3, t4 = st.tabs(["Heatmaps", "Structure & depth", "Timeline", "Hotspots & data"])
    with t1:
        a, b = st.columns(2)
        a.image(os.path.join(out, "chart_topview_heatmap.png"), caption="Top-view footfall density")
        b.image(os.path.join(out, "camera_footfall_heatmap.png"), channels="BGR", caption="Heat projected on the ground (camera view)")
        if os.path.exists(os.path.join(out, "output_dashboard.mp4")):
            st.video(open(os.path.join(out, "output_dashboard.mp4"), "rb").read())
            st.caption("If the video does not play in your browser, download it below (mp4v codec).")
    with t2:
        a, b = st.columns(2)
        if os.path.exists(os.path.join(out, "depth_map.png")):
            a.image(os.path.join(out, "depth_map.png"), caption="Estimated ground depth (metres)")
        b.image(os.path.join(out, "topview_structure.png"), caption="Scene rectified to top view")
        if os.path.exists(os.path.join(out, "chart_calibration.png")):
            st.image(os.path.join(out, "chart_calibration.png"), caption="Self-calibration: people used as a ruler")
        st.json(s["calibration"])
    with t3:
        st.image(os.path.join(out, "chart_timeline.png"))
    with t4:
        st.dataframe(pd.read_csv(os.path.join(out, "zone_hotspots.csv")).head(15), use_container_width=True)
        for fn in ["summary.json", "per_frame_metrics.csv", "zone_hotspots.csv", "output_dashboard.mp4"]:
            p = os.path.join(out, fn)
            if os.path.exists(p):
                st.download_button(f"Download {fn}", open(p, "rb").read(), file_name=fn)
