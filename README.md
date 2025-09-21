# VeryCOOOL

INPUTS
- `DATA_DIR`: local path to the folder containing the ~670 test videos (mp4/avi).
- `OUT_CSV`: final submission path, e.g., `./submissions/2coool_submit.csv`.

OUTPUT (final):
A CSV with these exact columns (quoted text fields):
video, Incident window start frame, Incident Detection, Crash Severity, Ego-car involved, Label, Number of Bicyclists/Scooters, Number of animals involved, Number of pedestrians involved, Number of vehicles involved (excluding ego-car), Caption Before Incident, Reason of Incident

REFERENCE LINKS (exact endpoints; keep a local `WEIGHTS.md` with these)
- Qwen2.5-VL (video VLM; Apache-2.0): https://github.com/QwenLM/Qwen2.5-VL  → HF ids:
  - Qwen/Qwen2.5-VL-7B-Instruct
  - Qwen/Qwen2.5-VL-32B-Instruct
  (model names and loading instructions in README). 
- Qwen2.5-Instruct (text-only decoder/reranker; Apache-2.0): https://github.com/QwenLM/Qwen2.5  (HF: e.g., Qwen/Qwen2.5-14B-Instruct) 
- Video-LLaVA (backup video VLM): https://aclanthology.org/2024.emnlp-main.342.pdf and code/models via HF (LanguageBind/Video-LLaVA-7B) 
- InternVideo2 (video encoder/proposals; Apache-2.0): https://github.com/OpenGVLab/InternVideo (HF example: OpenGVLab/InternVideo2-Stage1-1B-224p) :contentReference[oaicite:3]{index=3}
- RT-DETR (official in 🤗 Transformers; strong baseline detector): docs https://huggingface.co/docs/transformers/model_doc/rt_detr (HF model e.g., PekingU/rtdetr_r50vd) 
- OWL-ViT (open-vocab detector; Apache-2.0): https://huggingface.co/docs/transformers/en/model_doc/owlvit  (HF: google/owlvit-base-patch32 etc.) 
- ByteTrack (MOT; MIT): https://github.com/ifzhang/ByteTrack and https://github.com/FoundationVision/ByteTrack (mirrors) 
- OC-SORT (backup tracker; MIT): https://github.com/noahcao/OC_SORT 
- Video-Depth-Anything (video-consistent depth; Apache-2.0): https://github.com/DepthAnything/Video-Depth-Anything 
- SEA-RAFT (optical flow; BSD-3): paper → code link https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/01065.pdf (GitHub: https://github.com/princeton-vl/SEA-RAFT) :contentReference[oaicite:9]{index=9}
- TTC prior dataset (for optional TTC regressor; do NOT train on 2COOOL): https://openreview.net/forum?id=aiGN4UnNM7 (TSTTC) 
- pycocoevalcap (for CIDEr-D/METEOR proxy scoring/rerank): https://github.com/salaniz/pycocoevalcap 
- Transformers RT-DETR usage example & model ids: see docs above (has `from_pretrained` code). 

RUNTIME BASELINES
- Prefer GPU if present; else force CPU-friendly variants (smaller models, coarser sampling). All steps must stream videos frame-wise to avoid OOM.

----------------------------------------------------------------
PHASE 0 — ENV & PROBES (fail-fast)
Goal: Verify env, download checkpoints, and run a tiny sanity inference for each component.

0.1 Activate env and install core deps (non-breaking):
  conda activate globus
  python -m pip install --upgrade pip
  python -m pip install "transformers>=4.44" "accelerate>=0.33" "torchvision" "opencv-python" "timm" "einops" "numpy" "scikit-image" "scipy" "pandas" "pyyaml" "tqdm" "matplotlib" "tensorboard" "pycocoevalcap" "lap" "filterpy"

0.2 Video VLMs:
  - Try to load Qwen/Qwen2.5-VL-7B-Instruct and run a single-frame caption on a random frame.
  - BACKUP: LanguageBind/Video-LLaVA-7B if Qwen2.5-VL fails.

0.3 Video encoder for proposals:
  - Load OpenGVLab/InternVideo2-Stage1-1B-224p; extract features on a 2-sec window.
  - BACKUP: skip proposals in Phase 1 (use flow spikes only) if InternVideo2 load fails.

0.4 Detection & tracking:
  - Load RT-DETR (`PekingU/rtdetr_r50vd`) with Transformers, run on 1 frame.
    from transformers import RTDetrForObjectDetection, AutoImageProcessor
    proc = AutoImageProcessor.from_pretrained("PekingU/rtdetr_r50vd")
    model = RTDetrForObjectDetection.from_pretrained("PekingU/rtdetr_r50vd")
  - BACKUP: load OWL-ViT (`google/owlvit-base-patch32`) with a prompt list ["car","pedestrian","bicycle","scooter","animal"] if RT-DETR weights fail or speed is poor.

  - Install and run ByteTrack demo on synthetically generated detections (or COCO test frame).
  - BACKUP: OC-SORT if ByteTrack install fails.

0.5 Flow & Depth:
  - Clone SEA-RAFT and run the demo on 2 consecutive frames; save .flo and mag heatmap.
  - BACKUP: use RAFT ONNX on HF (opencv/optical_flow_estimation_raft) if SEA-RAFT build fails. :contentReference[oaicite:13]{index=13}
  - Clone Video-Depth-Anything and run a short sequence to get per-frame depth; save PNG depth maps.

SELF-CHECK (must pass all):
  - `./artifacts/phase0/` contains: one Qwen2.5-VL caption txt, one InternVideo2 feature npz, one RT-DETR json detection, one ByteTrack json tracks (on toy), one SEA-RAFT flow npy/png, one VDA depth png.
  - Log file `./logs/phase0.log` shows model versions and no fatal errors.

----------------------------------------------------------------
PHASE 1 — INCIDENT START LOCALIZATION (t*)
Goal: Predict the incident start frame t* per video using multi-cue signals.

1.1 Implement a sliding window over frames (e.g., stride 8–16) to compute:
  - Flow spike score: mean flow magnitude change from SEA-RAFT around each index.
  - Depth discontinuity: per-frame depth variance jump from VDA.
  - (Optional) InternVideo2 proposal score: average anomaly/event logits if available.

1.2 Fuse scores with a simple calibrated rule:
  - z-score each stream; find the earliest local maximum where flow z > τ1 and TTC proxy < τ2 (use 1/mean expansion rate from flow).
  - Smooth with forward/backward agreement (peak consistent in ±0.5 s).

1.3 Output `t_start` (frame index) and an uncertainty σ.

BACKUP:
  - If VDA/InternVideo2 fails, rely on SEA-RAFT spikes + simple hysteresis thresholding.

SELF-CHECK:
  - For 10 random videos, save `./artifacts/phase1/inspect_{id}.mp4` overlaying flow spikes and the chosen `t*`.
  - `./artifacts/phase1/t_start.jsonl` exists with keys {video_id, t_start, sigma} for all videos.

----------------------------------------------------------------
PHASE 2 — ACTORS, COUNTS, EGO-INVOLVEMENT
Goal: Produce counts for vehicles/pedestrians/animals/bicycles-scooters and decide ego involvement.

2.1 Run detection within [t*−Δ, t*+Δ] (Δ≈2 s):
  - Primary: RT-DETR (`PekingU/rtdetr_r50vd`) through Transformers; class map to {vehicle, pedestrian, bicycle}.
  - Run at 512–800 px short side (speed/accuracy trade-off).
  - Optional: Add OWL-ViT with prompts ["scooter","animal"] for rare categories; merge with NMS.

2.2 Tracking (ByteTrack):
  - Associate per-class tracks; deduplicate counts by unique track IDs in window.
  - Ego car ROI: define a bottom-center ROI box; mark ego-involvement if any non-ego track overlaps ROI near t* OR IoU spike against ego ROI.

BACKUP:
  - If RT-DETR is too slow/unavailable: use OWL-ViT only with text prompts; accept lower AP.
  - If ByteTrack install fails: OC-SORT.

SELF-CHECK:
  - Save `./artifacts/phase2/{id}_tracks.json` with per-class track counts; dump 5 visualization clips with track IDs overlaid.
  - `./artifacts/phase2/ego_flags.jsonl` contains a boolean per video.

CITATIONS: RT-DETR docs & ids; OWL-ViT docs; ByteTrack & OC-SORT repos. 

----------------------------------------------------------------
PHASE 3 — EVENT TYPING (hazard/accident/no), FINE LABEL, CAPTIONS
Goal: Zero-shot event typing + two captions (“before”, “reason”), grounded in tracks.

3.1 Build a scene summary for [t*−Δ, t*] and [t*, t*+Δ]:
  - Actors (from tracks), motions (speed proxy from bbox area delta), relative positions (left/center/right lanes by heuristics), interactions (close-pass, cut-in from TTC proxy).

3.2 Zero-shot typing:
  - Primary VLM: Qwen/Qwen2.5-VL-7B-Instruct. Prompt with the official taxonomy; include structured facts (actors, TTC, overlaps).
  - Ask for two fields separately: (A/H/N), and the fine “Incident Recognition” label string.

3.3 Captions:
  - “Caption Before Incident” from [t*−Δ,t*] scene; “Reason of Incident” from [t*,t*+Δ] with constraints: **no new entities beyond tracks**.
  - Produce N=5 candidates; score with CIDEr-D + METEOR using `pycocoevalcap`, pick top-1 (ties → shortest).

BACKUP:
  - If Qwen2.5-VL fails: use LanguageBind/Video-LLaVA-7B with equivalent prompts.
  - If metric libs fail: use a simpler reranker (length penalty + keyword coverage of actors/verbs).

SELF-CHECK:
  - For 10 videos, save a JSON with {video_id, predicted_incident, label, captions, VLM_confidence}; ensure strings exactly match the competition label set.
  - Verify no unseen nouns in captions (must exist in tracked classes list).

CITATIONS: Qwen2.5-VL & Video-LLaVA papers/repos; pycocoevalcap. 

----------------------------------------------------------------
PHASE 4 — SEVERITY & REASON VERIFICATION
Goal: Assign the required severity string and sanity-check the causal reason using physics cues.

4.1 Compute severity cues around t*:
  - Δflow@t* (SEA-RAFT), TTC_min (from relative scale/expansion or simple kinematics between closest track and ego ROI), IoU jump between two vehicles, and a motion-jerk proxy (frame-diff of average flow).
  - Feed into a fixed ruleset mapping to the exact severity strings.

4.2 Verify the “Reason of Incident” caption:
  - Ensure causal verb aligns with measured evidence (e.g., “turns left into oncoming traffic” requires lateral velocity + opposite-direction track present).
  - If mismatch, re-prompt VLM with the structured evidence and ask for a **one-sentence** reason aligned to evidence.

BACKUP:
  - If flow/depth fail entirely: rely on detection-only rules (e.g., collision IoU spike + sudden stop → higher severity; otherwise conservative).

SELF-CHECK:
  - Save `./artifacts/phase4/severity.jsonl` and 5 example overlays with TTC curve and chosen severity.

CITATIONS: SEA-RAFT, Video-Depth-Anything (for depth if used), TTC dataset (for priors). :contentReference[oaicite:16]{index=16}

----------------------------------------------------------------
PHASE 5 — FUSION & CSV ASSEMBLY (FULL RUN)
Goal: Produce the final CSV with strict type/label normalization, and run format checks.

5.1 Deterministic mapping:
  - Incident Detection: map {Accident→1, Hazard→0, No incident→-1}.
  - Ego-car involved: {True→1, False→0}.
  - Severity: one of the **exact** strings from the rules.
  - Label: one of the **exact** “Incident Recognition” strings from the spec.

5.2 Counts:
  - Unique track IDs per class in [t*−Δ, t*+Δ], excluding ego; ensure non-negative integers.

5.3 Captions:
  - Enclose in ASCII double quotes; strip newlines/commas by escaping; keep ≤1–2 sentences.

5.4 Write CSV to `OUT_CSV`. Provide a `--dry_run` mode that only processes N videos.

BACKUP:
  - If any field missing, fill with the safest valid default per spec (e.g., “unknown” label, zero counts) but DO LOG the fallback.

SELF-CHECK:
  - Validate schema: run a script `tools/validate_csv.py` that checks column order, label membership, integer ranges, quoting.
  - Randomly sample 10 rows and regenerate the textual report snippet used by organizers to ensure formatting parity.

----------------------------------------------------------------
PHASE 6 — SPEED/ROBUSTNESS TUNING (OPTIONAL)
- Batch SEA-RAFT and detector inference; cache frames at half-res if GPU VRAM tight.
- Add a consensus vote between Qwen2.5-VL and Video-LLaVA only when disagreement >1 rank; otherwise keep primary to save time.
- Provide a `--resume` switch that skips completed videos using a manifest.

----------------------------------------------------------------
QUICK CODE HINTS (snippets)

# OWL-ViT open-vocab detection (backup / rare classes)
from transformers import OwlViTProcessor, OwlViTForObjectDetection
proc = OwlViTProcessor.from_pretrained("google/owlvit-base-patch32")
model = OwlViTForObjectDetection.from_pretrained("google/owlvit-base-patch32")
# prompts = [["car","pedestrian","bicycle","scooter","animal"]]
# ... run on torchvision frames; postprocess with proc.post_process_object_detection(...)

# RT-DETR (primary detector)
from transformers import AutoImageProcessor, RTDetrForObjectDetection
proc = AutoImageProcessor.from_pretrained("PekingU/rtdetr_r50vd")
det = RTDetrForObjectDetection.from_pretrained("PekingU/rtdetr_r50vd")

# Qwen2.5-VL inference (video chunks → answers/captions)
# See README for exact processor usage; use -7B-Instruct by default.

# pycocoevalcap for reranking
# build candidate list, compute CIDEr-D & METEOR, choose top.

----------------------------------------------------------------
DONE WHEN
- `OUT_CSV` exists, passes the validator, and every video id has a row.
- For a 20-video dry run, manual inspection shows plausible t*, correct string labels, consistent counts, and grounded captions.
- All phases produce artifacts and logs without fatal errors.

REPORT BACK
At the end, print:
1) Runtime per stage (median over videos),
2) % of videos where backup models were used,
3) Any videos flagged by self-checks (low confidence, missing evidence),
4) A short “Playbook to improve” list (what to tune next).
