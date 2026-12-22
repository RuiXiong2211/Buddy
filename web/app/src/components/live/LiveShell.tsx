import { useEffect, useRef, type ReactNode } from "react";
import "../../styles/live.css";

interface LiveHeaderProps {
  title: string;
  meta: string;
  onLeave: () => void;
  children?: ReactNode;
}

export function LiveHeader({ title, meta, onLeave, children }: LiveHeaderProps) {
  return (
    <header className="live-head">
      <span className="brand">
        <i />
        Buddy
      </span>
      <button className="live-leave" type="button" onClick={onLeave}>
        Leave
      </button>
      <div className="live-title">
        <h1>{title}</h1>
        <p>{meta}</p>
      </div>
      {children}
    </header>
  );
}

export interface LiveQuestion {
  title: string;
  detail: string;
  confirmLabel: string;
  cancelLabel: string;
  danger: boolean;
}

interface LiveConfirmProps {
  question: LiveQuestion;
  onConfirm: () => void;
  onCancel: () => void;
}

export function LiveConfirm({ question, onConfirm, onCancel }: LiveConfirmProps) {
  const cancelRef = useRef<HTMLButtonElement | null>(null);

  useEffect(() => {
    cancelRef.current?.focus();
  }, [question]);

  return (
    <div
      className={`live-dock live-ask${question.danger ? " danger" : ""}`}
      role="group"
      aria-label={question.title}
      onKeyDown={(event) => {
        if (event.key === "Escape") onCancel();
      }}
    >
      <div className="live-ask-text">
        <div className="live-state">{question.title}</div>
        <p>{question.detail}</p>
      </div>
      <button
        className={`btn big ${question.danger ? "danger-solid" : "primary"}`}
        type="button"
        onClick={onConfirm}
      >
        {question.confirmLabel}
      </button>
      <button className="btn big" type="button" ref={cancelRef} onClick={onCancel}>
        {question.cancelLabel}
      </button>
    </div>
  );
}
