"""
dashboard/app.py  — FastAPI REST dashboard
Usage: uvicorn dashboard.app:app --reload
Then open: http://localhost:8000/docs
"""
import glob
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import yaml
import imageio_ffmpeg
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

app = FastAPI(title="PPE Compliance Dashboard", version="1.0")

OUTPUT_LOGS_DIR = Path("outputs/logs")
OUTPUT_LOGS_DIR.mkdir(parents=True, exist_ok=True)
UPLOADS_DIR = Path("outputs/uploads")
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

app.mount("/media", StaticFiles(directory=str(OUTPUT_LOGS_DIR)), name="media")
app.mount("/uploads", StaticFiles(directory=str(UPLOADS_DIR)), name="uploads")

WEB_UI_HTML = """
<!doctype html>
<html lang="en">
<head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1" />
    <title>PPE Video Analyzer</title>
    <style>
        :root {
            --bg: #f4efe6;
            --paper: #fff8ef;
            --ink: #21201c;
            --accent: #c7522a;
            --accent-2: #274c77;
            --ok: #2a9d8f;
            --warn: #e76f51;
            --line: #d9cbb7;
        }
        * { box-sizing: border-box; }
        body {
            margin: 0;
            font-family: "Segoe UI", Tahoma, Geneva, Verdana, sans-serif;
            color: var(--ink);
            background: radial-gradient(circle at 20% 10%, #fff9ef 0%, #f2e8d8 45%, #efe2cf 100%);
            min-height: 100vh;
        }
        .wrap {
            max-width: 1080px;
            margin: 28px auto;
            padding: 0 16px;
        }
        .title {
            background: linear-gradient(90deg, #2f3e46 0%, #354f52 45%, #52796f 100%);
            color: #fdf8ef;
            padding: 18px 20px;
            border-radius: 14px;
            box-shadow: 0 12px 25px rgba(26, 26, 26, 0.18);
            margin-bottom: 16px;
        }
        .title h1 { margin: 0; font-size: 1.5rem; }
        .title p { margin: 6px 0 0; opacity: 0.9; }
        .grid {
            display: grid;
            grid-template-columns: 350px 1fr;
            gap: 16px;
        }
        @media (max-width: 880px) {
            .grid { grid-template-columns: 1fr; }
        }
        .card {
            background: var(--paper);
            border: 1px solid var(--line);
            border-radius: 14px;
            padding: 16px;
            box-shadow: 0 8px 18px rgba(40, 30, 20, 0.08);
        }
        .field { margin-bottom: 12px; }
        .field label {
            display: block;
            margin-bottom: 6px;
            font-size: 0.92rem;
            font-weight: 600;
        }
        .field input, .field select {
            width: 100%;
            border: 1px solid #cdbca3;
            border-radius: 8px;
            padding: 10px;
            font-size: 0.95rem;
            background: #fffdf9;
        }
        button {
            width: 100%;
            border: 0;
            border-radius: 10px;
            padding: 11px 12px;
            font-size: 1rem;
            font-weight: 700;
            color: #fff;
            background: linear-gradient(90deg, var(--accent) 0%, #b33f1f 100%);
            cursor: pointer;
        }
        button[disabled] {
            opacity: 0.6;
            cursor: not-allowed;
        }
        .status {
            margin-top: 12px;
            font-size: 0.92rem;
            min-height: 20px;
        }
        .video-card video {
            width: 100%;
            max-height: 480px;
            background: #000;
            border-radius: 10px;
            border: 1px solid #5b5b5b;
        }
        .meta {
            display: grid;
            grid-template-columns: repeat(4, minmax(110px, 1fr));
            gap: 10px;
            margin-top: 10px;
        }
        @media (max-width: 700px) {
            .meta { grid-template-columns: repeat(2, minmax(120px, 1fr)); }
        }
        .metric {
            background: #fffdf9;
            border: 1px solid #d6c8b3;
            border-radius: 10px;
            padding: 10px;
        }
        .metric .k { font-size: 0.8rem; opacity: 0.8; }
        .metric .v { font-size: 1.05rem; font-weight: 700; margin-top: 2px; }
        .stage-list {
            margin: 10px 0 0;
            padding: 0;
            list-style: none;
            display: grid;
            grid-template-columns: repeat(3, minmax(110px, 1fr));
            gap: 10px;
        }
        .stage-list li {
            border-radius: 10px;
            padding: 9px;
            color: #fff;
            text-align: center;
            font-weight: 700;
        }
        .s1 { background: linear-gradient(90deg, #457b9d, #1d3557); }
        .s2 { background: linear-gradient(90deg, #f4a261, #e76f51); }
        .s3 { background: linear-gradient(90deg, #b7094c, #a4133c); }
        .small { font-size: 0.82rem; opacity: 0.88; margin-top: 6px; }
    </style>
</head>
<body>
    <div class="wrap">
        <section class="title">
            <h1>PPE Bounding Box Analyzer</h1>
            <p>Upload an MP4 to detect workers/PPE, draw annotations, and compute remediation stage 1/2/3 from violation severity and persistence.</p>
        </section>
        <main class="grid">
            <section class="card">
                <form id="uploadForm">
                    <div class="field">
                        <label for="video">Input MP4</label>
                        <input id="video" name="video" type="file" accept="video/mp4" required />
                    </div>
                    <div class="field">
                        <label for="zone">Zone</label>
                        <select id="zone" name="zone"></select>
                    </div>
                    <div class="field">
                        <label for="camera">Camera ID</label>
                        <input id="camera" name="camera" type="text" value="cam_0" />
                    </div>
                    <div class="field">
                        <label for="conf">Confidence</label>
                        <input id="conf" name="conf" type="number" step="0.01" min="0.05" max="0.95" value="0.40" />
                    </div>
                    <div class="field">
                        <label for="skip">Frame Skip</label>
                        <input id="skip" name="skip" type="number" min="1" max="6" value="2" />
                    </div>
                    <button id="runBtn" type="submit">Run Detection</button>
                    <div class="status" id="status"></div>
                </form>
            </section>
            <section class="card video-card">
                <video id="outVideo" controls></video>
                <div class="meta">
                    <div class="metric"><div class="k">Output File</div><div class="v" id="mFile">-</div></div>
                    <div class="metric"><div class="k">Violations</div><div class="v" id="mViolations">0</div></div>
                    <div class="metric"><div class="k">Zone</div><div class="v" id="mZone">-</div></div>
                    <div class="metric"><div class="k">Risk Mix</div><div class="v" id="mRisk">-</div></div>
                </div>
                <ul class="stage-list">
                    <li class="s1">Stage 1<br><span id="s1">0</span></li>
                    <li class="s2">Stage 2<br><span id="s2">0</span></li>
                    <li class="s3">Stage 3<br><span id="s3">0</span></li>
                </ul>
                <div class="small" id="metaExtra"></div>
            </section>
        </main>
    </div>

    <script>
        const form = document.getElementById("uploadForm");
        const statusEl = document.getElementById("status");
        const runBtn = document.getElementById("runBtn");
        const zoneEl = document.getElementById("zone");

        async function loadZones() {
            const resp = await fetch("/api/zones");
            const data = await resp.json();
            zoneEl.innerHTML = "";
            (data.zones || []).forEach((z) => {
                const opt = document.createElement("option");
                opt.value = z;
                opt.textContent = z;
                if (z === data.default_zone) opt.selected = true;
                zoneEl.appendChild(opt);
            });
        }

        function setStatus(text, color) {
            statusEl.textContent = text;
            statusEl.style.color = color || "#333";
        }

        function setMetrics(payload) {
            const video = document.getElementById("outVideo");
            video.src = payload.video_url + "?t=" + Date.now();

            document.getElementById("mFile").textContent = payload.output_video || "-";
            document.getElementById("mViolations").textContent = payload.summary.total_violations;
            document.getElementById("mZone").textContent = payload.summary.zone || "-";
            const riskParts = Object.entries(payload.summary.risk_levels || {}).map(([k, v]) => `${k}:${v}`);
            document.getElementById("mRisk").textContent = riskParts.join(" ") || "-";

            document.getElementById("s1").textContent = payload.summary.stage_counts["1"] || 0;
            document.getElementById("s2").textContent = payload.summary.stage_counts["2"] || 0;
            document.getElementById("s3").textContent = payload.summary.stage_counts["3"] || 0;

            document.getElementById("metaExtra").textContent = `CSV: ${payload.log_file}`;
        }

        form.addEventListener("submit", async (e) => {
            e.preventDefault();
            const fd = new FormData(form);
            setStatus("Uploading and processing video. This may take some time...", "#274c77");
            runBtn.disabled = true;

            try {
                const resp = await fetch("/api/process", { method: "POST", body: fd });
                const data = await resp.json();
                if (!resp.ok) {
                    throw new Error(data.detail || data.error || "Processing failed");
                }
                setMetrics(data);
                setStatus("Detection complete. Output video and remediation summary ready.", "#1b7f5c");
            } catch (err) {
                setStatus("Error: " + (err.message || String(err)), "#b42318");
            } finally {
                runBtn.disabled = false;
            }
        });

        loadZones().catch(() => setStatus("Could not load zones config", "#b42318"));
    </script>
</body>
</html>
"""

def latest_log():
    logs = sorted(glob.glob("outputs/logs/violations_*.csv"))
    return logs[-1] if logs else None


def latest_video():
    videos = sorted(glob.glob("outputs/logs/*.mp4"))
    return videos[-1] if videos else None


def _read_zones_config():
    cfg_path = Path("outputs/config/zones.yaml")
    if not cfg_path.exists():
        return {"default_zone": "general_area", "zones": {"general_area": {}}}
    with cfg_path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def _summarize_log(log_path: Path, fallback_zone: str = "unknown") -> dict:
    if not log_path.exists() or log_path.stat().st_size == 0:
        return {
            "total_violations": 0,
            "stage_counts": {"1": 0, "2": 0, "3": 0},
            "risk_levels": {},
            "zone": fallback_zone,
        }

    df = pd.read_csv(log_path)
    if df.empty:
        return {
            "total_violations": 0,
            "stage_counts": {"1": 0, "2": 0, "3": 0},
            "risk_levels": {},
            "zone": fallback_zone,
        }

    stage_counts = {"1": 0, "2": 0, "3": 0}
    raw_stage = df["remediation_tier"].fillna(0).astype(int).value_counts().to_dict()
    for k in (1, 2, 3):
        stage_counts[str(k)] = int(raw_stage.get(k, 0))

    risk_levels = df["risk_level"].fillna("unknown").value_counts().to_dict()
    zone = str(df["zone_id"].iloc[-1]) if "zone_id" in df.columns and not df.empty else "unknown"
    return {
        "total_violations": int(len(df)),
        "stage_counts": stage_counts,
        "risk_levels": {str(k): int(v) for k, v in risk_levels.items()},
        "zone": zone,
    }


def _transcode_for_web(input_path: Path) -> Path:
    """Convert OpenCV mp4v output to H.264/yuv420p for browser playback."""
    web_path = input_path.with_name(f"{input_path.stem}_web.mp4")
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg_exe,
        "-y",
        "-i",
        str(input_path),
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(web_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 or not web_path.exists() or web_path.stat().st_size == 0:
        return input_path
    return web_path


@app.get("/", response_class=HTMLResponse)
def root():
    return HTMLResponse(WEB_UI_HTML)


@app.get("/web", response_class=HTMLResponse)
def web_ui():
    return HTMLResponse(WEB_UI_HTML)


@app.get("/api/zones")
def list_zones():
    cfg = _read_zones_config()
    zones = list((cfg.get("zones") or {}).keys())
    if not zones:
        zones = ["general_area"]
    return {
        "zones": zones,
        "default_zone": cfg.get("default_zone", zones[0]),
    }


@app.post("/api/process")
async def process_video(
    video: UploadFile = File(...),
    zone: str = Form("general_area"),
    camera: str = Form("cam_0"),
    conf: float = Form(0.40),
    skip: int = Form(2),
):
    if not video.filename:
        raise HTTPException(status_code=400, detail="No filename provided")
    if not video.filename.lower().endswith(".mp4"):
        raise HTTPException(status_code=400, detail="Only .mp4 files are supported")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_name = Path(video.filename).name.replace(" ", "_")
    input_path = UPLOADS_DIR / f"{stamp}_{safe_name}"
    output_name = f"{Path(safe_name).stem}_annotated_{stamp}.mp4"
    output_path = OUTPUT_LOGS_DIR / output_name

    with input_path.open("wb") as fh:
        shutil.copyfileobj(video.file, fh)

    before_log = latest_log()
    cmd = [
        sys.executable,
        "pipeline/run_video.py",
        "--video",
        str(input_path),
        "--zone",
        zone,
        "--camera",
        camera,
        "--conf",
        str(conf),
        "--skip",
        str(max(1, int(skip))),
        "--no-display",
        "--output",
        str(output_path),
    ]

    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        err_msg = (proc.stderr or proc.stdout or "Video processing failed").strip()
        raise HTTPException(status_code=500, detail=err_msg[-2500:])

    served_path = _transcode_for_web(output_path)

    after_log = latest_log()
    if not after_log:
        raise HTTPException(status_code=500, detail="No violation log was generated")

    log_path = Path(after_log)
    summary = _summarize_log(log_path, fallback_zone=zone)
    return {
        "ok": True,
        "output_video": output_path.name,
        "video_url": f"/media/{served_path.name}",
        "log_file": str(log_path),
        "summary": summary,
    }


@app.get("/videos")
def list_videos():
    videos = sorted(OUTPUT_LOGS_DIR.glob("*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True)
    return {
        "count": len(videos),
        "videos": [
            {
                "name": p.name,
                "size_bytes": p.stat().st_size,
                "url": f"/media/{p.name}",
            }
            for p in videos
        ],
    }


@app.get("/videos/latest")
def get_latest_video():
    path = latest_video()
    if not path:
        return JSONResponse({"error": "No videos found"}, 404)

    p = Path(path)
    return {
        "name": p.name,
        "size_bytes": p.stat().st_size,
        "url": f"/media/{p.name}",
    }

@app.get("/summary")
def summary():
    path = latest_log()
    if not path: return JSONResponse({"error": "No logs found"}, 404)
    df = pd.read_csv(path)
    violations = df[df["compliance_verdict"]=="VIOLATION"]
    total = len(df)
    return {
        "total_events": total,
        "violations": len(violations),
        "compliance_rate_pct": round(100*(total-len(violations))/total,1) if total else 100,
        "log_file": path,
    }

@app.get("/violations")
def get_violations(limit: int = 50):
    path = latest_log()
    if not path: return JSONResponse({"error": "No logs found"}, 404)
    df = pd.read_csv(path)
    violations = df[df["compliance_verdict"]=="VIOLATION"].tail(limit)
    return violations.to_dict(orient="records")

@app.get("/by_zone")
def by_zone():
    path = latest_log()
    if not path: return {}
    df = pd.read_csv(path)
    return df[df["compliance_verdict"]=="VIOLATION"]["zone_id"].value_counts().to_dict()