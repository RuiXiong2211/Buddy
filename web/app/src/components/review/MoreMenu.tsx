import { useRef, type FocusEvent, type KeyboardEvent, type ReactNode } from "react";

export function MoreMenu({ about, children }: { about?: string; children: ReactNode }) {
  const menuRef = useRef<HTMLDetailsElement | null>(null);

  function close() {
    if (menuRef.current) menuRef.current.open = false;
  }

  function handleKeyDown(event: KeyboardEvent) {
    if (event.key !== "Escape" || !menuRef.current?.open) return;
    close();
    menuRef.current.querySelector("summary")?.focus();
  }

  function handleBlur(event: FocusEvent) {
    if (event.relatedTarget && !event.currentTarget.contains(event.relatedTarget)) close();
  }

  return (
    <details className="more-menu" ref={menuRef} onKeyDown={handleKeyDown} onBlur={handleBlur}>
      <summary className="btn">
        More{about && <span className="sr-only"> for {about}</span>}
      </summary>
      <div className="more-menu-items" onClick={close}>
        {children}
      </div>
    </details>
  );
}
