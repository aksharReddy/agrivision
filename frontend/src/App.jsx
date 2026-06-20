import { useState } from "react";

const API_URL = "http://localhost:8000";

function App() {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  function handleFile(e) {
    const selected = e.target.files[0];
    if (!selected) return;
    setFile(selected);
    setPreview(URL.createObjectURL(selected));
    setResult(null);
    setError(null);
  }

  async function handleSubmit(e) {
    e.preventDefault();
    if (!file) return;

    setLoading(true);
    setError(null);

    const form = new FormData();
    form.append("file", file);

    try {
      const res = await fetch(`${API_URL}/predict`, { method: "POST", body: form });
      if (!res.ok) throw new Error(`Server error: ${res.status}`);
      const data = await res.json();
      setResult(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  return (
    <div style={{ maxWidth: 640, margin: "40px auto", fontFamily: "system-ui, sans-serif", padding: "0 16px" }}>
      <h1 style={{ color: "#2d6a4f" }}>🌿 AgriVision</h1>
      <p style={{ color: "#555" }}>Upload a leaf photo to detect crop disease and get treatment advice.</p>

      <form onSubmit={handleSubmit}>
        <input type="file" accept="image/*" onChange={handleFile} style={{ display: "block", marginBottom: 12 }} />
        {preview && (
          <img src={preview} alt="leaf preview" style={{ width: "100%", maxHeight: 280, objectFit: "contain", borderRadius: 8, marginBottom: 12 }} />
        )}
        <button
          type="submit"
          disabled={!file || loading}
          style={{ background: "#2d6a4f", color: "#fff", padding: "10px 24px", border: "none", borderRadius: 6, cursor: "pointer", fontSize: 16 }}
        >
          {loading ? "Analysing..." : "Diagnose"}
        </button>
      </form>

      {error && <p style={{ color: "red", marginTop: 16 }}>{error}</p>}

      {result && (
        <div style={{ marginTop: 24, background: "#f0fdf4", border: "1px solid #bbf7d0", borderRadius: 8, padding: 20 }}>
          <h2 style={{ margin: 0, color: "#166534" }}>
            {result.disease.replace(/_/g, " ")}
          </h2>
          <p style={{ color: "#555" }}>Confidence: <strong>{(result.confidence * 100).toFixed(1)}%</strong></p>

          <details style={{ marginTop: 12 }}>
            <summary style={{ cursor: "pointer", color: "#2d6a4f" }}>Top 5 predictions</summary>
            <ol style={{ marginTop: 8 }}>
              {result.top5.map((item) => (
                <li key={item.disease}>
                  {item.disease.replace(/_/g, " ")} — {(item.confidence * 100).toFixed(1)}%
                </li>
              ))}
            </ol>
          </details>
        </div>
      )}
    </div>
  );
}

export default App;
