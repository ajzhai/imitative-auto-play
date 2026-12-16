// Environment tabs: show one panel per group, play its videos and pause the rest.
document.querySelectorAll(".tabs").forEach((tabs) => {
  const group = tabs.dataset.group;
  const buttons = tabs.querySelectorAll("button");
  const panels = document.querySelectorAll(`.panel[data-group="${group}"]`);

  buttons.forEach((button) => {
    button.addEventListener("click", () => {
      buttons.forEach((b) => b.setAttribute("aria-selected", String(b === button)));
      panels.forEach((panel) => {
        const show = panel.dataset.tab === button.dataset.tab;
        panel.hidden = !show;
        panel.querySelectorAll("video").forEach((video) => {
          if (show) {
            video.preload = "auto";
            video.currentTime = 0;
            video.play().catch(() => {});
          } else {
            video.pause();
          }
        });
      });
    });
  });
});
