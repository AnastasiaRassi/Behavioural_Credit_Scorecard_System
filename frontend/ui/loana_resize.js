// Drag Loana's top-left arrow to resize the card (it is pinned bottom-right).
// The size lives in CSS variables on <html>, so it survives Streamlit reruns.
(() => {
  const KEY = "loana_size";
  const root = document.documentElement;

  const apply = (size) => {
    root.style.setProperty("--loana-w", size.width + "px");
    root.style.setProperty("--loana-h", size.height + "px");
  };

  const saved = sessionStorage.getItem(KEY);
  if (saved) apply(JSON.parse(saved));

  document.addEventListener("pointerdown", (down) => {
    if (!down.target.closest(".loana-resize")) return;
    down.preventDefault();
    const box = down.target.closest(".st-key-loana_panel").getBoundingClientRect();
    let size = null;

    const move = (event) => {
      size = {
        width: Math.max(340, box.width + down.clientX - event.clientX),
        height: Math.max(480, box.height + down.clientY - event.clientY),
      };
      apply(size);
    };
    const stop = () => {
      document.removeEventListener("pointermove", move);
      document.removeEventListener("pointerup", stop);
      document.removeEventListener("pointercancel", stop);
      if (size) sessionStorage.setItem(KEY, JSON.stringify(size));
    };
    document.addEventListener("pointermove", move);
    document.addEventListener("pointerup", stop);
    document.addEventListener("pointercancel", stop);
  });

  // Double-click goes back to the default size.
  document.addEventListener("dblclick", (event) => {
    if (!event.target.closest(".loana-resize")) return;
    sessionStorage.removeItem(KEY);
    root.style.removeProperty("--loana-w");
    root.style.removeProperty("--loana-h");
  });
})();
