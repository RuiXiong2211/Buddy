import { useEffect, useState } from "react";
import { Link, useLocation } from "react-router-dom";
import { applyTheme, loadTheme, nextTheme, saveTheme, type ThemeMode } from "../utils/theme";
import { ModelsChip } from "./ModelsChip";

const NAV_ITEMS = [
  { to: "/", label: "Start", match: (path: string) => path === "/" },
  {
    to: "/live/system-design",
    label: "System design",
    match: (path: string) => path.startsWith("/live/system-design"),
  },
  {
    to: "/live/toastmasters",
    label: "Toastmasters",
    match: (path: string) => path.startsWith("/live/toastmasters"),
  },
  {
    to: "/review/system-design",
    label: "Review",
    match: (path: string) =>
      path.startsWith("/review") || path === "/system-design" || path === "/toastmasters",
  },
];

export function TopBar() {
  const location = useLocation();
  const [theme, setTheme] = useState<ThemeMode>(() => loadTheme());

  useEffect(() => {
    applyTheme(theme);
  }, [theme]);

  function handleCycleTheme() {
    const next = nextTheme(theme);
    setTheme(next);
    saveTheme(next);
  }

  return (
    <header className="topbar">
      <Link className="brand" to="/">
        <i />
        Buddy
      </Link>
      <nav className="nav" aria-label="Screens">
        {NAV_ITEMS.map((item) => (
          <Link
            key={item.to}
            to={item.to}
            aria-current={item.match(location.pathname) ? "page" : undefined}
          >
            {item.label}
          </Link>
        ))}
      </nav>
      <div className="topbar-actions">
        <ModelsChip />
        <button
          className="btn"
          type="button"
          aria-label="Colour theme"
          onClick={handleCycleTheme}
        >
          Theme: {theme}
        </button>
      </div>
    </header>
  );
}
