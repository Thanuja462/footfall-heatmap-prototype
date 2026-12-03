# Footfall Density & Congestion Heatmapping from Low-Quality CCTV

Prototype for the problem statement: *low-quality camera footage is not good enough
to identify groups of people manually.* Input is low-quality CCTV video. The system
estimates the structure and depth of the location, detects footfall density, and
generates a top-view heat density map with congestion levels.

## How it works

1. **Enhance**: non-local-means denoising plus bicubic upscaling restore noisy,
   compressed low-resolution frames (`footfall/enhance.py`).
2. **Detect and track**: YOLOv8 person detection with ByteTrack (tuned for blurry
   footage) gives each person a stable ID. Unique IDs give the footfall count
   (`footfall/detect.py`).
3. **Structure and depth (self-calibration)**: the people in the video act as a ruler.
   Person pixel height grows linearly with distance below the horizon. A fit through
   the median person height of each image band (so near and far people count
   equally) gives the horizon line and the camera height, and from these the
   metric depth of every ground pixel. No manual calibration is needed. A 4-point
   manual homography is optional (`footfall/geometry.py`).
4. **Density**: feet are projected onto the ground in metres. A Gaussian kernel per
   person gives density in persons/m². Congestion is graded with Fruin's pedestrian
   Level of Service (A–F) (`footfall/density.py`).
5. **Outputs**: live camera overlay, top-view map, cumulative footfall heatmap,
   hotspot table, timeline, CSV/JSON (`footfall/render.py`, `footfall/charts.py`).

## Install

```bash
pip install -r requirements.txt
```

The YOLOv8n weights are included in `weights/`. Python 3.9+, CPU is enough.

## Run

```bash
# command line
python run.py --video samples/lowq_cse_dept.mp4 --out outputs/demo

# your own footage, with optional manual calibration and camera field of view
python run.py --video cam1.mp4 --out outputs/cam1 --hfov 80
python run.py --video cam1.mp4 --out outputs/cam1 --homography config/manual_homography_example.json

# web dashboard (upload a clip, press Analyse)
streamlit run app.py
```

## Outputs (in the `--out` folder)

| File | What it is |
|---|---|
| `output_dashboard.mp4` | Camera view with ground heat + live top-view map side by side |
| `chart_topview_heatmap.png`, `topview_footfall_heatmap.png` | Cumulative top-view footfall heatmap (person-seconds/m²) |
| `camera_footfall_heatmap.png` | Same heat painted on the ground in the camera view |
| `depth_map.png` | Estimated ground depth with distance lines in metres |
| `topview_structure.png` | Scene rectified to a top (bird's-eye) view |
| `chart_timeline.png` | People in view, unique footfall, congestion level over time |
| `chart_calibration.png` | Self-calibration fit |
| `zone_hotspots.csv` | 2 m × 2 m zones ranked by footfall heat and peak density |
| `per_frame_metrics.csv`, `summary.json` | Raw metrics |

## Sample data

`samples/lowq_cse_dept.mp4` is 22 seconds of real CCTV footage from our CSE department
campus walkway (originally 1920×1080 at 25 fps). It was deliberately degraded to
480×270, blurred, darkened, with sensor noise and heavy JPEG compression (quality 20)
to mimic a poor CCTV feed.

## Results on the sample (22.4 s clip)

| Run | People found per frame | Unique footfall | Peak density | Camera height est. |
|---|---|---|---|---|
| Original 1080p video (reference) | 7.24 | 37 | 1.30 p/m² | 3.82 m |
| Degraded, no cleaning | 2.95 (41%) | 24 | 1.35 p/m² | 3.34 m |
| **Degraded + our cleaning** | **5.35 (74%)** | **30** | **1.32 p/m²** | **3.25 m** |

Cleaning method study (people detected on the degraded clip as % of the original,
every 4th frame): none 43%, CLAHE 31%, gamma 34%, **NLM denoise + upscale 72%**.

Folders: `outputs/demo` (full run with video), `outputs/reference_original_1080p`
and `outputs/ablation_no_cleaning` (comparison runs).

## Known limitations

- On very poor footage, small far-away people are still missed (74% found here), so
  counts are on the low side. A stronger detector or a density-regression model
  (e.g. CSRNet) is the next step, and also handles very dense crowds.
- Self-calibration assumes mostly flat ground and an average height of 1.7 m. On this
  footage the camera-height estimate from the poor video is within 15% of the estimate
  from the original. Depth scale also depends on the camera field of view (`--hfov`).
- Tracking may lose people on poor footage, which changes the unique-footfall count.
