import { useEffect, useState } from "react";
import { applyTheme, loadTheme, saveTheme, type ThemeMode } from "../utils/theme";

export function useTheme(): [ThemeMode, (next: ThemeMode) => void] {
  const [theme, setTheme] = useState<ThemeMode>(() => loadTheme());

  useEffect(() => {
    applyTheme(theme);
  }, [theme]);

  function changeTheme(next: ThemeMode) {
    setTheme(next);
    saveTheme(next);
  }

  return [theme, changeTheme];
}
