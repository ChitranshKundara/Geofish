"""GeoFish-AI console: Scanner, Detection Results, Live HUD, Taxonomy Archive.

Local hosting only:  streamlit run src/dashboard/app.py
"""

from __future__ import annotations

import io
import json
import sys
import tempfile
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st

SRC = Path(__file__).resolve().parent.parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

ROOT = Path(__file__).resolve().parent.parent.parent
OUT = ROOT / "outputs"

CLASS_COMMON = {"rohu": "Rohu", "mrigal": "Mrigal", "catla": "Catla",
                "common_carp": "Common carp", "grass_carp": "Grass carp",
                "silver_carp": "Silver carp", "magur": "Magur",
                "singhi": "Singhi", "murrel": "Murrel / Snakehead",
                "tilapia": "Tilapia"}


@st.cache_resource(show_spinner=False)
def _engine():
    import inference as inf
    return inf


def engine():
    return _engine()

st.set_page_config(page_title="GeoFish-AI", layout="wide", menu_items={})
st.markdown("""<style>
.stApp { background: #0b1229; color: #dce1ff; }
div[data-testid="stMetric"] { background: #181e36; border: 1px solid #2d344c;
  border-radius: 10px; padding: 8px; }
.stButton>button { background: #00f0ff; color: #00363a; font-weight: 800;
  border-radius: 10px; }
div[data-testid="stVerticalBlockBorderWrapper"] { border-color: #2d344c; border-radius: 12px; }
h2, h3 { letter-spacing: 0.02em; }
#MainMenu, footer, .stDeployButton, [data-testid="stStatusWidget"] { display: none; }
.block { border: 1px solid #2d344c; border-radius: 12px; padding: 12px; margin-bottom: 12px; }
.busy { border: 1px solid #ffcecb; border-radius: 12px; padding: 12px; margin-bottom: 12px;
  background: #3a1620; }
.step { color: #00f0ff; font-weight: 700; }
</style>""", unsafe_allow_html=True)

locked = bool(st.session_state.get("scanning"))
st.title("GeoFish-AI — freshwater fish monitoring")
st.caption("models load on first scan — upload to begin | "
           "hydrophone: planned upgrade 1 | live camera: coming")
if locked:
    st.markdown('<div class="busy">WORKING — scan in progress, inputs locked until it finishes.</div>',
                unsafe_allow_html=True)
nav = st.radio("screens", ["Multimodal Scanner", "AI Detection Results",
                           "Live Telemetry HUD", "Taxonomy Archive"],
               horizontal=True, label_visibility="collapsed", disabled=locked)

# ---------------- Scanner ----------------
if nav == "Multimodal Scanner":
    left, right = st.columns([3, 2])
    with left:
        with st.container(border=True):
            st.markdown('<span class="step">STEP 1 — input</span>', unsafe_allow_html=True)
            st.caption("Upload first — tuning and RUN unlock after the file lands.")
            mod = st.radio("modality", ["Optical image", "Pond video",
                                        "Hydrophone audio (planned)", "Live stream (HUD)"],
                           horizontal=True, disabled=locked, key="modality")
            up = None
            if mod == "Optical image":
                up = st.file_uploader("drop a fish photo", type=["jpg", "jpeg", "png"],
                                      disabled=locked, key="up_image")
            elif mod == "Pond video":
                up = st.file_uploader("drop a pond clip", type=["mp4", "avi", "mov"],
                                      disabled=locked, key="up_video")
            elif mod.startswith("Hydrophone"):
                st.warning("Upgrade 1 — no acoustic model exists yet. This tab stays disabled until labelled call data is added.")
            else:
                st.info("Live camera goes to the Live Telemetry HUD screen. Video files can be previewed there today.")
        with st.container(border=True):
            st.markdown('<span class="step">STEP 2 — tune (optional)</span>', unsafe_allow_html=True)
            with st.form("scan_form", clear_on_submit=False):
                c1, c2 = st.columns(2)
                area = c1.number_input("pond area (m²)", value=500.0, min_value=1.0, disabled=locked)
                depth = c2.number_input("pond depth (m)", value=1.5, min_value=0.1, disabled=locked)
                c3, c4 = st.columns(2)
                clean = c3.checkbox("clean input first", value=True, disabled=locked)
                uw = c4.checkbox("underwater enhance", value=False, disabled=locked)
                thresh = st.slider("unknown threshold", 0.3, 0.9, 0.6, 0.05, disabled=locked,
                                   help="below this confidence the box is reported as unknown")
                go = st.form_submit_button("STEP 3 — RUN GEOFISH-AI PREDICTION",
                                           disabled=up is None or locked)
        status_box = st.container()
    with right:
        st.subheader("Result matrix")
        res_box = st.container()

    if go and up is not None:
        if st.session_state.get("scanning"):
            st.warning("a scan is already running — wait for it to finish")
            st.stop()
        st.session_state["scanning"] = True
        try:
            suffix = Path(up.name).suffix
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f:
                f.write(up.getbuffer())
                tmp = Path(f.name)
            if mod == "Optical image":
                with status_box:
                    st.markdown('<div class="block">STEP 1/3 — loading models (first run only, ~30s)…</div>',
                                 unsafe_allow_html=True)
                    prog = st.progress(0, text="working…")
                    def _cb(i, n):
                        prog.progress(i / max(n, 1), text=f"STEP 3/3 — classifying box {i}/{n}")
                entry = engine().run_image(tmp, "auto", clean=clean, underwater=uw,
                                            cls_thresh=thresh, area_m2=area, depth_m=depth,
                                            on_box=_cb)
                with status_box:
                    prog.progress(1.0, text="done")
                with res_box:
                    with st.container(border=True):
                        st.image(entry["annotated_path"],
                                 caption=f"{entry['scan_id']} — {entry['count_known']}/{entry['count']} known")
                    m1, m2, m3 = st.columns(3)
                    m1.metric("fish (known)", entry["count_known"])
                    m2.metric("areal N/m²", entry["areal_N_per_m2"])
                    m3.metric("volumetric N/m³", entry["volumetric_N_per_m3"])
                    with st.container(border=True):
                        st.caption("detections (top 25 by confidence)")
                        dets = sorted(entry["detections"], key=lambda d: d["confidence"], reverse=True)
                        st.table(pd.DataFrame(dets[:25])[["species", "confidence", "box"]]
                                 if dets else pd.DataFrame())
                        if len(dets) > 25:
                            st.caption(f"+ {len(dets) - 25} more in the CSV download")
                            buf = io.StringIO()
                            pd.DataFrame(dets).to_csv(buf, index=False)
                            st.download_button("full detections CSV", buf.getvalue(),
                                               f"{entry['scan_id']}.csv")
                    if entry["cleaning"]:
                        with st.expander("input cleaning log"):
                            st.json(entry["cleaning"])
                    if entry.get("note"):
                        st.warning(entry["note"])
            else:
                frames = engine().sample_video_frames(tmp)
                st.info(f"{len(frames)} sampled frames → per-frame counts below. "
                        "Full tracking (ByteTrack IDs) runs once the detector weights are loaded.")
                counts = []
                det2 = engine().find_detector()
                if det2 is not None:
                    m = engine().get_detector(det2)
                    bar = st.progress(0, text="detecting per frame…")
                    for i, fr in enumerate(frames):
                        r = m.predict(fr, verbose=False)[0]
                        counts.append(len(r.boxes))
                        bar.progress((i + 1) / len(frames))
                    bar.empty()
                with res_box:
                    if counts:
                        st.line_chart(counts)
                        st.metric("peak frame count", max(counts))
                        st.metric("mean frame count", round(sum(counts) / len(counts), 1))
                    else:
                        st.warning("no detector weights - video counting needs a trained detector.")
        except Exception as err:
            with res_box:
                st.error(f"scan failed cleanly (nothing queued, just retry): {type(err).__name__}: {err}")
        finally:
            st.session_state["scanning"] = False

    with right:
        st.caption("Past scans live in the Taxonomy Archive tab →")

# ---------------- Detection Results (dual view) ----------------
elif nav == "AI Detection Results":
    st.subheader("Dual view — evidence vs taxonomy")
    reg = engine().read_registry()
    if not reg:
        st.info("No scans yet — run one from the Scanner.")
    else:
        pick = st.selectbox("scan", [f"{e['scan_id']} · {e.get('file')}" for e in reg])
        e = next(x for x in reg if x["scan_id"] == pick.split(" · ")[0])
        ev, tx = st.columns(2)
        with ev:
            with st.container(border=True):
                st.caption("ingested evidence")
                art = engine().PRED / e.get("art", "")
                if art.exists():
                    st.image(str(art))
                dets = e.get("detections", [])
                st.table(pd.DataFrame(dets[:50])[["species", "confidence", "box"]]
                         if dets else pd.DataFrame())
                if len(dets) > 50:
                    st.caption(f"+ {len(dets) - 50} more in the CSV export")
        with tx:
            with st.container(border=True):
                st.caption("prediction output")
            hab = engine().load_habitat()
            dets = [d for d in e.get("detections", []) if d["species"] != "unknown"]
            if dets:
                top = max(dets, key=lambda d: d["confidence"])
                common = CLASS_COMMON.get(top["species"], top["species"])
                st.header(f"{common} — {top['confidence']:.0%}")
                h = hab.get(common, {})
                st.write(f"*{top['species']}* · {h.get('scientific_name', '')}")
                st.write(f"habitat: {h.get('habitat', '—')}")
                st.progress(top["confidence"])
                st.write("runner-up hypotheses")
                for c, p in (top.get("top3") or [])[1:]:
                    st.write(f"{CLASS_COMMON.get(c, c)} — {p:.2f} (rejected by margin)")
            else:
                st.warning("nothing confidently identified — all boxes unknown or no fish. "
                           "Upload a clearer photo.")
            col1, col2 = st.columns(2)
            col1.download_button("export JSON", json.dumps(e, indent=2), f"{e['scan_id']}.json")
            if e.get("detections"):
                buf = io.StringIO()
                pd.DataFrame(e["detections"]).to_csv(buf, index=False)
                col2.download_button("export CSV", buf.getvalue(), f"{e['scan_id']}.csv")

# ---------------- Live HUD ----------------
elif nav == "Live Telemetry HUD":
    st.subheader("Live HUD — simulated stream (video file stands in for the camera)")
    up = st.file_uploader("drop a pond clip to simulate live", type=["mp4", "avi", "mov"])
    st.button("Connect ROV / pond camera", disabled=True,
              help="needs detector weights + camera — coming after the models land")
    if up is not None:
        with tempfile.NamedTemporaryFile(delete=False, suffix=Path(up.name).suffix) as f:
            f.write(up.getbuffer())
            tmp = Path(f.name)
        frames = engine().sample_video_frames(tmp, stride=10, max_frames=60)
        st.session_state["hud_n"] = len(frames)
        det2 = engine().find_detector()
        counts = []
        if det2 is not None:
            st.session_state["scanning"] = True
            try:
                m = engine().get_detector(det2)
                bar = st.progress(0, text="scanning sampled frames…")
                for i, fr in enumerate(frames):
                    counts.append(len(m.predict(fr, verbose=False)[0].boxes))
                    bar.progress((i + 1) / len(frames),
                                  text=f"frame {i + 1}/{len(frames)} — {counts[-1]} fish")
                bar.empty()
            finally:
                st.session_state["scanning"] = False
        if counts:
            i = st.slider("stream position (sampled frame)", 0, len(frames) - 1, 0)
            c1, c2 = st.columns([3, 2])
            c1.image(cv2.cvtColor(frames[i], cv2.COLOR_BGR2RGB),
                     caption=f"frame {i} — {counts[i]} fish")
            with c2:
                st.metric("TARGET LOCK — fish in frame", counts[i])
                st.line_chart(counts)
                st.metric("peak so far", max(counts[:i + 1]))
        else:
            st.warning("HUD needs detector weights - train one first.")

# ---------------- Archive ----------------
else:
    st.subheader("Taxonomy Archive")
    reg = engine().read_registry()
    m1, m2 = st.columns(2)
    m1.metric("scans catalogued", len(reg))
    known = [d for e in reg for d in e.get("detections", []) if d["species"] != "unknown"]
    m2.metric("confident IDs", len(known))
    species = sorted({d["species"] for e in reg for d in e.get("detections", [])})
    f = st.multiselect("filter by label", species)
    cards = [e for e in reg if not f or any(d["species"] in f for d in e.get("detections", []))]
    for e in cards[:24]:
        with st.container(border=True):
            c1, c2 = st.columns([1, 3])
            art = engine().PRED / e.get("art", "")
            if art.exists():
                c1.image(str(art))
            c2.write(f"**{e['scan_id']}** · {e.get('file')} · {e.get('time')} · "
                     f"model {e.get('model')} · {e.get('count_known')}/{e.get('count')} known · "
                     f"areal {e.get('areal_N_per_m2')} N/m²")
    if reg:
        if st.button("clear scan history"):
            engine().REGISTRY.write_text("")
            st.rerun()
        buf = io.StringIO()
        pd.DataFrame([{k: e.get(k) for k in ("scan_id", "time", "modality", "file", "model",
                                            "count", "count_known")} for e in reg]).to_csv(buf, index=False)
        st.download_button("export archive CSV", buf.getvalue(), "geofish_archive.csv")
