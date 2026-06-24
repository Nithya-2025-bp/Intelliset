import React, { useMemo, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  Check,
  ChevronDown,
  Download,
  FileSpreadsheet,
  Loader2,
  Play,
  RefreshCcw,
  Search,
  Sparkles,
  Upload,
  Wand2,
} from "lucide-react";
import "./styles.css";

const API_BASE = import.meta.env.VITE_API_BASE || "http://127.0.0.1:8002";

const MODES = [
  {
    id: "codes",
    label: "New Codes",
    icon: Wand2,
    endpoint: "/codes/suggest-new",
  },
  {
    id: "ml",
    label: "ML",
    icon: Sparkles,
    endpoint: "/ml/predict-missing",
  },
  {
    id: "known",
    label: "Known Values",
    icon: Search,
    endpoint: "/candidates",
  },
];

function buildForm(file, fields) {
  const form = new FormData();
  form.append("file", file);

  Object.entries(fields).forEach(([key, value]) => {
    form.append(key, value);
  });

  return form;
}

async function postForm(endpoint, form) {
  const response = await fetch(`${API_BASE}${endpoint}`, {
    method: "POST",
    body: form,
  });

  if (!response.ok) {
    const text = await response.text();
    throw new Error(text || `Request failed with ${response.status}`);
  }

  return response.json();
}

function normalizeRows(mode, payload) {
  if (!payload) {
    return [];
  }

  if (mode === "codes") {
    return (payload.suggestion_rows || []).map((row) => ({
      rowIndex: row.row_index,
      status: row.status,
      sourceText: row.source_value,
      sourceColumn: row.source_column,
      sourceValues: {
        [row.source_column]: row.source_value,
      },
      options: (row.suggestions || []).map((suggestion) => ({
        value: suggestion.value,
        status: suggestion.status,
        confidence: "",
        evidence: suggestion.reason,
      })),
    }));
  }

  const rows = mode === "ml" ? payload.prediction_rows || [] : payload.candidate_rows || [];

  return rows.map((row) => ({
    rowIndex: row.row_index,
    status: row.status,
    reason: row.reason,
    sourceValues: row.source_values || {},
    sourceText: Object.values(row.source_values || {}).join(" "),
    options: (row.candidates || []).map((candidate) => ({
      value: candidate.value,
      status: row.status,
      confidence: candidate.confidence,
      evidence: Array.isArray(candidate.evidence)
        ? candidate.evidence.join(", ")
        : candidate.reason || "",
    })),
  }));
}

function downloadBlob(blob, filename) {
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
  URL.revokeObjectURL(url);
}

function App() {
  const [file, setFile] = useState(null);
  const [headers, setHeaders] = useState([]);
  const [targetColumn, setTargetColumn] = useState("");
  const [sourceColumn, setSourceColumn] = useState("");
  const [mode, setMode] = useState("codes");
  const [maxRows, setMaxRows] = useState(50);
  const [maxTrainRows, setMaxTrainRows] = useState(10000);
  const [sampleRows, setSampleRows] = useState(true);
  const [randomSeed, setRandomSeed] = useState(42);
  const [loading, setLoading] = useState(false);
  const [exporting, setExporting] = useState(false);
  const [error, setError] = useState("");
  const [payload, setPayload] = useState(null);
  const [selected, setSelected] = useState({});

  const currentMode = MODES.find((item) => item.id === mode);
  const rows = useMemo(() => normalizeRows(mode, payload), [mode, payload]);
  const selectedRows = Object.values(selected);
  const loadingMessage = mode === "ml"
    ? `Training ML model on up to ${Number(maxTrainRows).toLocaleString()} rows`
    : "Loading";

  const statusSummary = payload?.status_summary || {};

  async function handleFileChange(event) {
    const nextFile = event.target.files?.[0];

    if (!nextFile) {
      return;
    }

    setFile(nextFile);
    setPayload(null);
    setSelected({});
    setError("");
    setLoading(true);

    try {
      const uploadPayload = await postForm("/upload", buildForm(nextFile, {}));
      setHeaders(uploadPayload.headers || []);
      setTargetColumn(uploadPayload.headers?.[0] || "");
      setSourceColumn("");
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  async function runMode() {
    if (!file || !targetColumn) {
      setError("Choose a file and target column.");
      return;
    }

    setLoading(true);
    setError("");
    setPayload(null);
    setSelected({});

    const fields = {
      target_column: targetColumn,
      max_rows: maxRows,
      sample_rows: sampleRows,
      random_seed: randomSeed,
    };

    if (mode === "codes") {
      fields.source_column = sourceColumn;
      fields.max_suggestions = 5;
    }

    if (mode === "ml") {
      fields.max_train_rows = maxTrainRows;
    }

    try {
      const result = await postForm(currentMode.endpoint, buildForm(file, fields));
      setPayload(result);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  function selectOption(row, option) {
    setSelected((current) => ({
      ...current,
      [row.rowIndex]: {
        row_index: row.rowIndex,
        value: option.value,
        status: option.status || row.status,
        source: mode,
        confidence: option.confidence,
        evidence: option.evidence,
      },
    }));
  }

  function clearSelection(rowIndex) {
    setSelected((current) => {
      const next = { ...current };
      delete next[rowIndex];
      return next;
    });
  }

  async function exportSelected() {
    if (!file || !targetColumn || selectedRows.length === 0) {
      return;
    }

    setExporting(true);
    setError("");

    const form = buildForm(file, {
      target_column: targetColumn,
      selections_json: JSON.stringify(selectedRows),
    });

    try {
      const response = await fetch(`${API_BASE}/exports/completed-dataset`, {
        method: "POST",
        body: form,
      });

      if (!response.ok) {
        throw new Error(await response.text());
      }

      const blob = await response.blob();
      downloadBlob(blob, "intelliset_export.zip");
    } catch (err) {
      setError(err.message);
    } finally {
      setExporting(false);
    }
  }

  return (
    <main className="app-shell">
      <section className="toolbar">
        <div className="brand">
          <FileSpreadsheet size={26} />
          <div>
            <h1>IntelliSet</h1>
            <span>{file?.name || "No file loaded"}</span>
          </div>
        </div>

        <label className="file-button">
          <Upload size={18} />
          <input type="file" accept=".csv,.tsv,.txt,.xlsx" onChange={handleFileChange} />
        </label>

        <button className="icon-button" type="button" onClick={runMode} disabled={loading || !file}>
          {loading ? <Loader2 className="spin" size={18} /> : <Play size={18} />}
        </button>

        <button className="icon-button" type="button" onClick={() => setSelected({})} disabled={!selectedRows.length}>
          <RefreshCcw size={18} />
        </button>

        <button className="export-button" type="button" onClick={exportSelected} disabled={!selectedRows.length || exporting}>
          {exporting ? <Loader2 className="spin" size={18} /> : <Download size={18} />}
          Export {selectedRows.length || ""}
        </button>
      </section>

      <section className="controls">
        <label>
          <span>Target</span>
          <select value={targetColumn} onChange={(event) => setTargetColumn(event.target.value)}>
            {headers.map((header) => (
              <option key={header} value={header}>
                {header}
              </option>
            ))}
          </select>
          <ChevronDown className="select-icon" size={16} />
        </label>

        <label>
          <span>Source</span>
          <select value={sourceColumn} onChange={(event) => setSourceColumn(event.target.value)} disabled={mode !== "codes"}>
            <option value="">Auto</option>
            {headers
              .filter((header) => header !== targetColumn)
              .map((header) => (
                <option key={header} value={header}>
                  {header}
                </option>
              ))}
          </select>
          <ChevronDown className="select-icon" size={16} />
        </label>

        <div className="segmented">
          {MODES.map((item) => {
            const Icon = item.icon;
            return (
              <button
                type="button"
                key={item.id}
                className={item.id === mode ? "active" : ""}
                onClick={() => {
                  setMode(item.id);
                  setPayload(null);
                  setSelected({});
                }}
              >
                <Icon size={16} />
                {item.label}
              </button>
            );
          })}
        </div>

        <label className="compact">
          <span>Rows</span>
          <input type="number" min="1" max="1000" value={maxRows} onChange={(event) => setMaxRows(event.target.value)} />
        </label>

        {mode === "ml" && (
          <label className="compact">
            <span>Train</span>
            <input
              type="number"
              min="100"
              step="1000"
              value={maxTrainRows}
              onChange={(event) => setMaxTrainRows(event.target.value)}
            />
          </label>
        )}

        <label className="toggle">
          <input type="checkbox" checked={sampleRows} onChange={(event) => setSampleRows(event.target.checked)} />
          <span>Sample</span>
        </label>

        <label className="compact">
          <span>Seed</span>
          <input type="number" value={randomSeed} onChange={(event) => setRandomSeed(event.target.value)} />
        </label>
      </section>

      {error && <div className="error-panel">{error}</div>}

      <section className="summary-strip">
        <Metric label="Completed" value={payload?.completed_row_count ?? "-"} />
        <Metric label="Missing" value={payload?.missing_row_count ?? "-"} />
        <Metric label="Returned" value={payload?.returned_row_count ?? (rows.length || "-")} />
        <Metric label="High" value={statusSummary.HIGH_CONFIDENCE ?? "-"} />
        <Metric label="Review" value={statusSummary.REVIEW_RECOMMENDED ?? "-"} />
        <Metric label="Low" value={statusSummary.LOW_CONFIDENCE ?? "-"} />
      </section>

      <section className="results">
        <div className="results-head">
          <h2>Review Queue</h2>
          <span>{selectedRows.length} selected</span>
        </div>

        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Row</th>
                <th>Status</th>
                <th>Source</th>
                <th>Suggested Values</th>
                <th>Chosen</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((row) => {
                const chosen = selected[row.rowIndex];

                return (
                  <tr key={row.rowIndex}>
                    <td>{row.rowIndex}</td>
                    <td>
                      <span className={`status ${row.status}`}>{row.status}</span>
                    </td>
                    <td>
                      <SourceValues values={row.sourceValues} fallback={row.sourceText} />
                    </td>
                    <td>
                      <div className="options">
                        {row.options.map((option) => (
                          <button
                            type="button"
                            key={`${row.rowIndex}-${option.value}`}
                            className={chosen?.value === option.value ? "choice selected" : "choice"}
                            onClick={() => selectOption(row, option)}
                          >
                            <span>{option.value}</span>
                            {option.confidence !== "" && <small>{Math.round(option.confidence * 100)}%</small>}
                          </button>
                        ))}
                      </div>
                    </td>
                    <td>
                      {chosen ? (
                        <button type="button" className="chosen" onClick={() => clearSelection(row.rowIndex)}>
                          <Check size={15} />
                          {chosen.value}
                        </button>
                      ) : (
                        <span className="empty">-</span>
                      )}
                    </td>
                  </tr>
                );
              })}
              {!rows.length && (
                <tr>
                  <td colSpan="5" className="blank-state">
                    {loading ? loadingMessage : "No results"}
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </section>
    </main>
  );
}

function Metric({ label, value }) {
  return (
    <div className="metric">
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}

function SourceValues({ values, fallback }) {
  const entries = Object.entries(values || {}).slice(0, 4);

  if (!entries.length) {
    return <span>{fallback || "-"}</span>;
  }

  return (
    <div className="source-values">
      {entries.map(([key, value]) => (
        <div key={key}>
          <b>{key}</b>
          <span>{String(value || "-")}</span>
        </div>
      ))}
    </div>
  );
}

createRoot(document.getElementById("root")).render(<App />);
