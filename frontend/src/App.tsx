import { useEffect, useState } from "react";
import type { FormEvent } from "react";

type AnalysisResult = {
  comment_id: string;
  parent_comment_id: string | null;
  published_at: string | null;
  original_text: string;
  content_source: string | null;
  timestamp_seconds: number | null;
  detected_language: string;
  offensive_prediction: string;
  hate_prediction: string;
  hate_confidence: number | null;
  review_required: boolean;
  hate_notice: string;
  hate_category: string | null;
  confidence: number | null;
  explanation: {
    method: string;
    important_words: string[];
    interpretation: string;
  };
  model_verified: boolean;
  notice: string;
};

type LinkAnalysisResult = {
  analysis_id: string;
  source_name: string;
  extracted_text: string[];
  comments: AnalysisResult[];
  summary: Record<string, unknown>;
};

type InputMode = "manual" | "link";

const API_URL = "http://127.0.0.1:8001";

export default function App() {
  const [inputMode, setInputMode] = useState<InputMode>("manual");
  const [manualText, setManualText] = useState("");
  const [socialLink, setSocialLink] = useState("");
  const [pastedComments, setPastedComments] = useState("");
  const [result, setResult] = useState<AnalysisResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [modelStatus, setModelStatus] = useState("checking");
  const [linkResult, setLinkResult] = useState<LinkAnalysisResult | null>(null);
  const commentsWereRetrieved =
    linkResult?.summary.comments_retrieved === true;
  const analyzedCommentCount =
    typeof linkResult?.summary.comments_analyzed === "number"
      ? linkResult.summary.comments_analyzed
      : 0;
  const pastedCommentCount =
    typeof linkResult?.summary.comments_pasted === "number"
      ? linkResult.summary.comments_pasted
      : 0;
  const commentStatus = linkResult?.summary.comments_status;
  const commentRetrievalLabel = commentsWereRetrieved
    ? `${analyzedCommentCount}${commentStatus === "partial" ? " (partial)" : ""}`
    : commentStatus === "not_configured"
      ? "API key required"
      : commentStatus === "unavailable" ||
          commentStatus === "temporarily_unavailable"
        ? "Unavailable"
        : commentStatus === "not_supported"
          ? "Not supported"
          : "Not fetched";

  useEffect(() => {
    fetch(`${API_URL}/api/health`)
      .then((response) => response.json())
      .then((data) => setModelStatus(data.model_status))
      .catch(() => setModelStatus("backend unavailable"));
  }, []);

  async function analyse(event: FormEvent) {
    event.preventDefault();
    setLoading(true);
    setError("");
    setResult(null);
    setLinkResult(null);

    try {
      const value = inputMode === "manual" ? manualText.trim() : socialLink.trim();
      if (!value) {
        throw new Error(
          inputMode === "manual"
            ? "Enter the text you want to analyse."
            : "Paste a public social-media link.",
        );
      }
      const response = await fetch(
        `${API_URL}/api/analyze/${inputMode === "manual" ? "manual" : "source"}`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            text: value,
            ...(inputMode === "link" ? { comments_text: pastedComments } : {}),
          }),
        },
      );

      if (!response.ok) {
        const body = await response.json().catch(() => ({}));
        throw new Error(
          typeof body.detail === "string"
            ? body.detail
            : `API returned ${response.status}`,
        );
      }
      const payload = await response.json();
      if (inputMode === "link") {
        setLinkResult(payload as LinkAnalysisResult);
      } else {
        setResult(payload as AnalysisResult);
      }
    } catch (requestError) {
      setError(
        requestError instanceof Error
          ? requestError.message
          : "Unable to analyse this content.",
      );
    } finally {
      setLoading(false);
    }
  }

  function clear() {
    setManualText("");
    setSocialLink("");
    setPastedComments("");
    setResult(null);
    setLinkResult(null);
    setError("");
  }

  return (
    <main className="page-shell">
      <header className="topbar">
        <div className="brand">
          <div className="brand-mark">M</div>
          <div>
            <strong>MaEnglish</strong>
            <span>Content Analysis</span>
          </div>
        </div>
        <div className={`status ${modelStatus === "baseline_loaded" ? "ready" : ""}`}>
          <span />
          {modelStatus === "baseline_loaded" ? "Models ready" : modelStatus}
        </div>
      </header>

      <section className="hero">
        <div>
          <p className="eyebrow">Social content analysis</p>
          <h1>Analyse text or a social-media link.</h1>
        </div>
        <p className="hero-copy">
          Choose one input option at a time. Offensive estimates support
          Malayalam and Manglish; hate estimates are currently English-only.
        </p>
      </section>

      <section className="workspace">
        <form className="input-card" onSubmit={analyse}>
          <nav className="mode-tabs" aria-label="Choose analysis type">
            <button
              type="button"
              className={inputMode === "manual" ? "active" : ""}
              aria-pressed={inputMode === "manual"}
              disabled={loading}
              onClick={() => {
                setInputMode("manual");
                setError("");
                setResult(null);
                setLinkResult(null);
              }}
            >
              Manual text
            </button>
            <button
              type="button"
              className={inputMode === "link" ? "active" : ""}
              aria-pressed={inputMode === "link"}
              disabled={loading}
              onClick={() => {
                setInputMode("link");
                setError("");
                setResult(null);
                setLinkResult(null);
              }}
            >
              Social-media link
            </button>
          </nav>
          <div className="card-heading">
            <div>
              <span className="step">01</span>
              <h2>{inputMode === "manual" ? "Manual text" : "Post link"}</h2>
            </div>
            {inputMode === "manual" && <span>{manualText.length} / 5000</span>}
          </div>
          {inputMode === "manual" ? (
            <>
              <label htmlFor="manual-text">Enter text to analyse</label>
              <textarea
                id="manual-text"
                value={manualText}
                onChange={(event) => setManualText(event.target.value)}
                maxLength={5000}
                placeholder="Paste Malayalam, Manglish, English, or mixed-language text..."
              />
            </>
          ) : (
            <>
              <label htmlFor="social-link">Paste a public post or reel URL</label>
              <input
                id="social-link"
                type="url"
                value={socialLink}
                onChange={(event) => setSocialLink(event.target.value)}
                placeholder="https://www.instagram.com/..."
                required
              />
              <p className="input-note">
                Add optional comments below, one per line. Public post media is
                analyzed when accessible; restricted content is reported, not guessed.
              </p>
              <label htmlFor="pasted-comments">Comments (optional)</label>
              <textarea
                id="pasted-comments"
                value={pastedComments}
                onChange={(event) => setPastedComments(event.target.value)}
                maxLength={50000}
                placeholder="Paste comments here, one comment per line..."
              />
            </>
          )}
          {error && <p className="error">{error}</p>}
          <div className="actions">
            <button type="button" className="button-secondary" onClick={clear}>
              Clear
            </button>
            <button type="submit" className="button-primary" disabled={loading}>
              {loading
                ? "Analysing..."
                : inputMode === "manual"
                  ? "Analyse text"
                  : "Analyse link"}
            </button>
          </div>
        </form>

        <div className="result-card">
          <div className="card-heading">
            <div>
              <span className="step">02</span>
              <h2>Analysis</h2>
            </div>
            {result && (
              <span className={result.model_verified ? "verified" : "unverified"}>
                {result.model_verified ? "Baseline model" : "Unverified"}
              </span>
            )}
            {linkResult && (
              <span className="verified">{linkResult.analysis_id}</span>
            )}
          </div>

          {!result && !linkResult ? (
            <div className="empty-state">
              <div className="empty-icon">Aa</div>
              <h3>Waiting for text</h3>
              <p>Choose manual text or a social-media link to begin.</p>
            </div>
          ) : result ? (
            <div className="results">
              <div className="prediction-grid">
                <article>
                  <span>Detected language</span>
                  <strong>{result.detected_language}</strong>
                </article>
                <article>
                  <span>Offensive-language estimate</span>
                  <strong>{result.offensive_prediction}</strong>
                </article>
                <article>
                  <span>Offensive score</span>
                  <strong>
                    {result.confidence === null
                      ? "Unavailable"
                      : `${Math.round(result.confidence * 100)}%`}
                  </strong>
                </article>
                <article>
                  <span>Hate / non-hate estimate</span>
                  <strong>{result.hate_prediction ?? "Unavailable"}</strong>
                  {result.hate_confidence !== null && (
                    <small>
                      {Math.round(result.hate_confidence * 100)}% model score
                    </small>
                  )}
                </article>
              </div>

              <p className="notice">{result.hate_notice}</p>
              <article className="explanation">
                <span>Baseline explanation</span>
                <p>{result.explanation.interpretation}</p>
                {result.explanation.important_words.length > 0 && (
                  <div className="word-list">
                    {result.explanation.important_words.map((word) => (
                      <b key={word}>{word}</b>
                    ))}
                  </div>
                )}
              </article>

              <p className="notice">{result.notice}</p>
              {result.hate_category === null && (
                <p className="category-note">
                  Five-category hate classification is not trained.
                </p>
              )}
            </div>
          ) : linkResult ? (
            <div className="results">
              <div className="prediction-grid">
                <article>
                  <span>Source</span>
                  <strong>{linkResult.source_name}</strong>
                </article>
                <article>
                  <span>Text items analysed</span>
                  <strong>{linkResult.comments.length}</strong>
                </article>
                <article>
                  <span>Offensive</span>
                  <strong>{String(linkResult.summary.offensive ?? 0)}</strong>
                </article>
                <article>
                  <span>Hate</span>
                  <strong>{String(linkResult.summary.hate ?? 0)}</strong>
                </article>
                <article>
                  <span>Offensive, not hate</span>
                  <strong>
                    {String(linkResult.summary.offensive_not_hate ?? 0)}
                  </strong>
                </article>
                <article>
                  <span>Comment status</span>
                  <strong>{commentRetrievalLabel}</strong>
                  {pastedCommentCount > 0 && (
                    <small>{pastedCommentCount} pasted comment(s) included</small>
                  )}
                </article>
              </div>
              {linkResult.extracted_text.length > 0 && (
                <article className="explanation">
                  <span>Extracted content</span>
                  {linkResult.extracted_text.map((text, index) => (
                    <p key={`${index}-${text.slice(0, 20)}`}>{text}</p>
                  ))}
                </article>
              )}
              {typeof linkResult.summary.retrieval_note === "string" && (
                <p className="notice">{linkResult.summary.retrieval_note}</p>
              )}
              {linkResult.comments.map((comment, index) => (
                <article className="explanation" key={`${comment.comment_id}-${index}`}>
                  <span>
                    {comment.comment_id}
                    {comment.parent_comment_id &&
                      ` · reply to ${comment.parent_comment_id}`}
                    {" · "}
                    {(comment.content_source ?? "post_text").replace(/_/g, " ")}
                    {comment.timestamp_seconds !== null &&
                      ` · ${Math.floor(comment.timestamp_seconds)}s`}
                    {" · "}
                    {comment.detected_language}
                    {comment.published_at && ` · ${comment.published_at}`}
                  </span>
                  <p>
                    <strong>Offensive: {comment.offensive_prediction}</strong>
                    {" | "}
                    <strong>
                      Hate: {comment.hate_prediction ?? "Uncertain"}
                    </strong>
                    {" - "}
                    {comment.original_text}
                  </p>
                  {comment.review_required && (
                    <small>Review required</small>
                  )}
                  <small>{comment.hate_notice}</small>
                </article>
              ))}
              <a
                className="button-primary pdf-link"
                href={`${API_URL}/api/analyze/${linkResult.analysis_id}/pdf`}
                target="_blank"
                rel="noreferrer"
              >
                Download PDF report
              </a>
            </div>
          ) : null}
        </div>
      </section>
    </main>
  );
}
