import { useEffect, useState } from "react";

/** The theme actually applied to <html> (dark, light), updated when it changes. */
export function useEffTheme(): string {
  const [t, setT] = useState(() => document.documentElement.dataset.theme ?? "dark");
  useEffect(() => {
    const mo = new MutationObserver(() => setT(document.documentElement.dataset.theme ?? "dark"));
    mo.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
    setT(document.documentElement.dataset.theme ?? "dark");
    return () => mo.disconnect();
  }, []);
  return t;
}
