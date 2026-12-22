import { Link, useLocation } from "react-router-dom";
import { useTheme } from "../hooks/useTheme";
import { nextTheme } from "../utils/theme";
import { ModelsChip } from "./ModelsChip";

const NAV_ITEMS = [
  { to: "/", label: "Start", match: (path: string) => path === "/" },
  {
    to: "/review",
    label: "Review",
    match: (path: string) =>
      path.startsWith("/review") || path === "/system-design" || path === "/toastmasters",
  },
];

export function TopBar() {
  const location = useLocation();
  const [theme, changeTheme] = useTheme();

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
        {location.pathname !== "/" && <ModelsChip />}
        <button
          className="btn"
          type="button"
          aria-label={`Theme: ${theme}, change colour theme`}
          onClick={() => changeTheme(nextTheme(theme))}
        >
          Theme: {theme}
        </button>
      </div>
    </header>
  );
}
