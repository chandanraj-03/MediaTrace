import React, { useEffect, useRef, useState } from "react";

const API_BASE = import.meta.env.VITE_API_BASE || "";
const VIDEO_EXT_RE = /\.(mp4|webm|mov|avi|mkv)$/i;

function isVideoFile(file) {
  if (!file) return false;
  return (file.type || "").startsWith("video/") || VIDEO_EXT_RE.test(file.name || "");
}

export default function App() {
  const [file, setFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState("");
  const [numFrames, setNumFrames] = useState(12);
  const [aggregation, setAggregation] = useState("mean_logit");
  const [cropMode, setCropMode] = useState("multi_crop");
  const [dragOver, setDragOver] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);
  const [health, setHealth] = useState(null);
  const inputRef = useRef(null);

  const selectedIsVideo = isVideoFile(file);

  useEffect(() => {
    fetch(`${API_BASE}/health`)
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => setHealth(d))
      .catch(() => setHealth(null));
  }, []);

  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
    };
  }, [previewUrl]);

  const handleSelectFile = (selected) => {
    if (!selected) return;
    setError("");
    setResult(null);
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setFile(selected);
    setPreviewUrl(URL.createObjectURL(selected));
  };

  const handleAnalyze = async () => {
    if (!file) return;
    setLoading(true);
    setError("");
    try {
      const form = new FormData();
      form.append("file", file);
      const params = selectedIsVideo
        ? `?num_frames=${numFrames}&aggregation=${encodeURIComponent(aggregation)}&crop_mode=${encodeURIComponent(cropMode)}`
        : "";
      const resp = await fetch(`${API_BASE}/api/v1/analyze${params}`, {
        method: "POST",
        body: form,
      });
      const data = await resp.json();
      if (!resp.ok) {
        throw new Error(data.detail || `Request failed (${resp.status})`);
      }
      setResult(data);
    } catch (err) {
      setError(err.message || "Analysis failed.");
    } finally {
      setLoading(false);
    }
  };

  const handleDownloadReport = async (format) => {
    if (!file) return;
    try {
      const form = new FormData();
      form.append("file", file);
      const videoParams = selectedIsVideo
        ? `&num_frames=${numFrames}&aggregation=${encodeURIComponent(aggregation)}&crop_mode=${encodeURIComponent(cropMode)}`
        : "";
      const resp = await fetch(
        `${API_BASE}/api/v1/report?report_format=${format}${videoParams}`,
        {
          method: "POST",
          body: form,
        }
      );
      if (!resp.ok) throw new Error(`Report generation failed (${resp.status})`);
      const blob = await resp.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      const stem = file.name.replace(/\.[^.]+$/, "");
      a.href = url;
      a.download = `${stem}_mediatrace_report.${format}`;
      a.click();
      URL.revokeObjectURL(url);
    } catch (err) {
      setError(err.message || "Could not download report.");
    }
  };

  const isFake = result?.prediction === "AI-GENERATED";
  const visualCards = result
    ? [
        {
          key: "original_224",
          title: "Preprocessed Spatial Input (224x224)",
          desc: "EXIF-stripped RGB image center-cropped for ResNet50 and ViT-Tiny.",
        },
        {
          key: "cnn_gradcam",
          title: "Branch A: ResNet50 Grad-CAM",
          desc: "Local texture & spatial gradient attribution from ResNet50 layer4.",
        },
        {
          key: "vit_attention",
          title: "Branch B: ViT-Tiny Attention Rollout",
          desc: "Aggregated multi-block CLS attention map across global patch tokens.",
        },
        {
          key: "fft_spectrum",
          title: "Branch C: 2D FFT Log-Magnitude",
          desc: "Centered Hann-windowed luminance spectrum from native-resolution crop.",
        },
        {
          key: "raps_profile",
          title: "Branch C: 1D RAPS Profile",
          desc: "Radially averaged power spectrum vs. validation REAL baseline.",
        },
      ]
    : [];

  return (
    <div className="container">
      <header className="header">
        <div>
          <h1>MediaTrace — Option C</h1>
          <p>
            Multi-Branch Image &amp; Video Forensics: ResNet50 + ViT-Tiny + 2D FFT &amp; RAPS
          </p>
        </div>
        <div className={`status-pill ${health?.model_loaded ? "ok" : "bad"}`}>
          {health?.model_loaded
            ? `API Ready • ${health.device.toUpperCase()} (${health.checkpoint})`
            : "Backend Checkpoint Pending / Offline"}
        </div>
      </header>

      <div className="top-grid">
        <section className="panel">
          <div
            className={`dropzone ${dragOver ? "active" : ""}`}
            onClick={() => inputRef.current?.click()}
            onDragOver={(e) => {
              e.preventDefault();
              setDragOver(true);
            }}
            onDragLeave={() => setDragOver(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDragOver(false);
              handleSelectFile(e.dataTransfer.files?.[0]);
            }}
          >
            <input
              ref={inputRef}
              type="file"
              accept=".jpg,.jpeg,.png,.webp,.mp4,.webm,.mov,.avi,.mkv,image/jpeg,image/png,image/webp,video/*"
              hidden
              onChange={(e) => handleSelectFile(e.target.files?.[0])}
            />
            <strong>
              Click or drop an image (JPEG, PNG, WEBP up to 10 MB) or video (MP4, WEBM, MOV, AVI up to 50 MB)
            </strong>
            <div style={{ color: "var(--muted)", fontSize: "0.84rem", marginTop: 4 }}>
              Images strip EXIF metadata; videos sample uniformly spaced frames and analyze them as a group.
            </div>
          </div>

          {previewUrl && (
            <div className="preview-box">
              {selectedIsVideo ? (
                <video src={previewUrl} controls muted playsInline />
              ) : (
                <img src={previewUrl} alt="Upload preview" />
              )}
            </div>
          )}

          {selectedIsVideo && (
            <div className="video-options">
              <label>
                Sampled Frames (Group Size)
                <select
                  value={numFrames}
                  onChange={(e) => setNumFrames(Number(e.target.value))}
                  disabled={loading}
                >
                  <option value={8}>8 frames</option>
                  <option value={12}>12 frames (Recommended)</option>
                  <option value={16}>16 frames</option>
                  <option value={24}>24 frames</option>
                </select>
              </label>
              <label>
                Group Aggregation
                <select
                  value={aggregation}
                  onChange={(e) => setAggregation(e.target.value)}
                  disabled={loading}
                >
                  {health?.temporal_model_loaded && (
                    <option value="temporal">Temporal Attention Head</option>
                  )}
                  <option value="mean_logit">Mean Logit (Recommended)</option>
                  <option value="max_prob">Max AI Probability</option>
                  <option value="majority_vote">Majority Vote</option>
                </select>
              </label>
              <label>
                Spatial Coverage
                <select
                  value={cropMode}
                  onChange={(e) => setCropMode(e.target.value)}
                  disabled={loading || aggregation === "temporal"}
                >
                  <option value="multi_crop">5-Crop Full Frame (Recommended)</option>
                  <option value="center">Center Crop Only</option>
                </select>
              </label>
            </div>
          )}

          <div className="actions">
            <button onClick={handleAnalyze} disabled={!file || loading}>
              {loading
                ? "Analyzing..."
                : selectedIsVideo
                  ? "Analyze Video"
                  : "Analyze Image"}
            </button>
            {result && (
              <>
                <button className="secondary" onClick={() => handleDownloadReport("html")}>
                  Download HTML Report
                </button>
                <button className="secondary" onClick={() => handleDownloadReport("json")}>
                  Download JSON
                </button>
              </>
            )}
          </div>

          {error && <div className="error-msg">{error}</div>}
        </section>

        <section className="panel">
          <h2 style={{ marginTop: 0, fontSize: "1.1rem" }}>Forensic Assessment</h2>
          {!result ? (
            <p style={{ color: "var(--muted)" }}>
              Upload an image or video and click{" "}
              <strong>{selectedIsVideo ? "Analyze Video" : "Analyze Image"}</strong> to inspect the
              fused prediction, calibrated confidence estimate, and branch explanations.
            </p>
          ) : (
            <>
              <div className={`verdict ${isFake ? "fake" : "real"}`}>
                {result.prediction}
              </div>
              <div>
                Calibrated Confidence: <strong>{(result.confidence * 100).toFixed(2)}%</strong>
              </div>
              <div className="meter-track">
                <div
                  className={`meter-fill ${isFake ? "fake" : "real"}`}
                  style={{ width: `${Math.min(100, Math.max(0, result.confidence * 100))}%` }}
                />
              </div>
              <div style={{ color: "var(--muted)", fontSize: "0.84rem" }}>
                P(AI) Calibrated: {(result.ai_probability_calibrated * 100).toFixed(2)}% | Raw:{" "}
                {(result.ai_probability_raw * 100).toFixed(2)}% | Val Threshold:{" "}
                {result.decision_threshold} | Temp: {result.temperature}
              </div>

              <table className="meta-table">
                <tbody>
                  <tr>
                    <td>Filename</td>
                    <td>{result.metadata.filename}</td>
                  </tr>
                  <tr>
                    <td>Dimensions</td>
                    <td>
                      {result.metadata.width} &times; {result.metadata.height} px
                    </td>
                  </tr>
                  <tr>
                    <td>Format / Size</td>
                    <td>
                      {result.metadata.format} (
                      {result.metadata.file_size_bytes >= 1024 * 1024
                        ? `${(result.metadata.file_size_bytes / (1024 * 1024)).toFixed(2)} MB`
                        : `${(result.metadata.file_size_bytes / 1024).toFixed(1)} KB`}
                      )
                    </td>
                  </tr>
                  {result.media_type === "video" ? (
                    <>
                      <tr>
                        <td>Video Stream</td>
                        <td>
                          {result.metadata.duration_sec != null
                            ? `${result.metadata.duration_sec}s`
                            : "N/A"}{" "}
                          {result.metadata.fps != null ? `@ ${result.metadata.fps} fps` : ""}
                        </td>
                      </tr>
                      <tr>
                        <td>Frame Group</td>
                        <td>
                          {result.metadata.sampled_frames} sampled / {result.metadata.total_frames}{" "}
                          total ({result.aggregation_method || "mean_logit"})
                        </td>
                      </tr>
                    </>
                  ) : (
                    <tr>
                      <td>EXIF Stripped</td>
                      <td>{result.metadata.has_exif ? "Present (stripped)" : "None"}</td>
                    </tr>
                  )}
                  <tr>
                    <td>Active Branches</td>
                    <td>{result.active_branches.join(" + ")}</td>
                  </tr>
                </tbody>
              </table>
            </>
          )}
        </section>
      </div>

      {result && (
        <>
          {result.media_type === "video" && result.frame_results?.length > 0 && (
            <section className="panel frame-strip-panel">
              <div className="frame-strip-header">
                <h2>Sampled Frame Group ({result.frame_results.length} Frames)</h2>
                <span>
                  Representative frame #{result.representative_frame_index} highlighted for
                  explainability maps below
                </span>
              </div>
              <div className="frame-strip">
                {result.frame_results.map((fr) => {
                  const frameFake = fr.prediction === "AI-GENERATED";
                  return (
                    <div
                      key={fr.frame_index}
                      className={`frame-card ${fr.is_representative ? "rep" : ""}`}
                    >
                      {fr.thumbnail_b64 && (
                        <img
                          src={`data:image/jpeg;base64,${fr.thumbnail_b64}`}
                          alt={`Frame ${fr.frame_index}`}
                        />
                      )}
                      <div className="frame-meta-row">
                        <strong>#{fr.frame_index}</strong>
                        <span>{fr.timestamp_sec.toFixed(2)}s</span>
                      </div>
                      <span className={`frame-badge ${frameFake ? "fake" : "real"}`}>
                        {fr.prediction}
                      </span>
                      <div className="frame-meta-row">
                        <span>P(AI)</span>
                        <span>{(fr.ai_probability_calibrated * 100).toFixed(1)}%</span>
                      </div>
                      {fr.is_representative && (
                        <div style={{ color: "var(--accent)", fontWeight: 600 }}>
                          Representative
                        </div>
                      )}
                    </div>
                  );
                })}
              </div>
            </section>
          )}

          {result.media_type === "video" && (
            <div style={{ color: "var(--muted)", fontSize: "0.86rem", marginBottom: 12 }}>
              Visual explanations below are computed on representative frame #
              {result.representative_frame_index}.
            </div>
          )}

          <section className="visual-grid">
            {visualCards.map((card) => {
              const b64 = result.visuals_png_b64?.[card.key];
              if (!b64) return null;
              return (
                <div key={card.key} className="vis-card">
                  <h3>{card.title}</h3>
                  <img src={`data:image/png;base64,${b64}`} alt={card.title} />
                  <p>{card.desc}</p>
                </div>
              );
            })}
          </section>

          <section className="caveat-box">
            <strong>Scientific Limitations &amp; Interpretation Caveats</strong>
            <ul>
              {result.caveats.map((c, idx) => (
                <li key={idx}>{c}</li>
              ))}
            </ul>
          </section>
        </>
      )}
    </div>
  );
}
