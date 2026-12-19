import { useState } from "react";
import { useApi } from "../api";
import { errorMessage } from "../utils/errors";

export interface ImageReviewSectionProps {
  sessionId: string;
  allowSessionDiagram: boolean;
  defaultQuestion: string;
  subtitle: string;
}

export function ImageReviewSection({
  sessionId,
  allowSessionDiagram,
  defaultQuestion,
  subtitle,
}: ImageReviewSectionProps) {
  const api = useApi();
  const [question, setQuestion] = useState(defaultQuestion);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [fileName, setFileName] = useState<string | null>(null);
  const [usingDiagram, setUsingDiagram] = useState(false);
  const [dragOver, setDragOver] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [answer, setAnswer] = useState<string | null>(null);
  const [statusError, setStatusError] = useState<string | null>(null);

  function handleFile(file: File | undefined) {
    if (!file || !file.type.startsWith("image/")) {
      setStatusError("Choose a PNG or JPEG image.");
      return;
    }
    setStatusError(null);
    setUsingDiagram(false);
    setFileName(file.name);
    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result === "string") {
        setPreviewUrl(reader.result);
      }
    };
    reader.readAsDataURL(file);
  }

  function handleUseDiagram() {
    setStatusError(null);
    setUsingDiagram(true);
    setPreviewUrl(null);
    setFileName(null);
  }

  async function handleReview() {
    setSubmitting(true);
    setAnswer("Reviewing the image…");
    try {
      const response = await api.reviewImage({
        sessionId,
        question,
        useSessionDiagram: usingDiagram,
        fileName: fileName ?? undefined,
      });
      setAnswer(response.answer);
    } catch (error) {
      setAnswer(errorMessage(error, "Image review failed."));
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <section className="card stack">
      <div>
        <h2>Ask about an image</h2>
        <p className="dim">{subtitle}</p>
      </div>
      <label
        className={dragOver ? "drop over" : "drop"}
        onDragEnter={(event) => {
          event.preventDefault();
          setDragOver(true);
        }}
        onDragOver={(event) => {
          event.preventDefault();
          setDragOver(true);
        }}
        onDragLeave={() => setDragOver(false)}
        onDrop={(event) => {
          event.preventDefault();
          setDragOver(false);
          handleFile(event.dataTransfer.files[0]);
        }}
      >
        <div>
          {previewUrl ? (
            <>
              <img alt="Selected image" src={previewUrl} />
              <br />
              <span className="faint" style={{ fontSize: "0.8125rem" }}>
                {fileName} (stays on this computer)
              </span>
            </>
          ) : usingDiagram ? (
            <>
              Using the diagram saved with this session
              <br />
              <span className="faint" style={{ fontSize: "0.8125rem" }}>
                Exported when the session ended
              </span>
            </>
          ) : (
            <>
              Drop an image here, or choose a file
              <br />
              <span className="faint" style={{ fontSize: "0.8125rem" }}>
                PNG or JPEG. Larger images are shrunk to 1,024 px on the long edge.
              </span>
            </>
          )}
        </div>
        <input
          type="file"
          accept="image/*"
          hidden
          onChange={(event) => handleFile(event.target.files?.[0])}
        />
      </label>
      {statusError && (
        <div className="banner warn" role="alert">
          <div className="grow">{statusError}</div>
        </div>
      )}
      {allowSessionDiagram && (
        <div className="row">
          <button className="btn" type="button" onClick={handleUseDiagram}>
            Use this session&apos;s diagram
          </button>
        </div>
      )}
      <label className="stack" style={{ gap: 6 }}>
        <span className="dim" style={{ fontSize: "0.8125rem" }}>
          Your question
        </span>
        <textarea
          rows={2}
          value={question}
          onChange={(event) => setQuestion(event.target.value)}
        />
      </label>
      <div className="row">
        <button
          className="btn primary"
          type="button"
          disabled={submitting}
          onClick={() => void handleReview()}
        >
          Review image
        </button>
        <span className="faint" style={{ fontSize: "0.8125rem" }}>
          Buddy is unavailable while the image is reviewed, about 10 seconds.
        </span>
      </div>
      {answer && (
        <div className="card flat answer" aria-live="polite">
          {answer}
        </div>
      )}
      <p className="faint" style={{ fontSize: "0.8125rem" }}>
        Tested on 8 simple images. Dense documents, small print and several images at once are
        untested.
      </p>
    </section>
  );
}
