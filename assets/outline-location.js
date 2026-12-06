// MyST builds the outline after hydration and replaces it on lesson navigation.
function render() {
  let frame = 0;

  function update() {
    frame = 0;
    const navbar = document.querySelector('.myst-top-nav');
    const readingLine = Math.ceil(navbar?.getBoundingClientRect().bottom || 0) + 1;
    const atBottom = window.scrollY > 0 &&
      Math.ceil(window.scrollY + window.innerHeight) >= document.documentElement.scrollHeight;
    // At the bottom of the page the last heading may never reach the navbar.
    const cutoff = atBottom ? window.innerHeight : readingLine;

    for (const list of document.querySelectorAll('.myst-outline-list')) {
      const links = Array.from(list.querySelectorAll(':scope > li > a[href^="#"]'));
      const current = links.findLast((link) => {
        const heading = document.getElementById(link.getAttribute('href').slice(1));
        if (!heading?.getClientRects().length) return false;
        if (heading.getBoundingClientRect().top > cutoff) return false;

        // Activities get a hidden heading immediately before their box. Once the
        // box scrolls away, the prose belongs to the surrounding section again.
        const box = heading.nextElementSibling;
        return !heading.id.startsWith('activity-') || !box?.matches('.myst-admonition-tip') ||
          box.getBoundingClientRect().bottom > readingLine;
      });

      list.toggleAttribute('data-notes-track-location', true);
      const previous = list.querySelector('a[aria-current="location"]');
      if (previous !== (current ?? null)) {
        previous?.removeAttribute('aria-current');
        current?.setAttribute('aria-current', 'location');
      }
    }
  }

  function schedule() {
    if (!frame) frame = requestAnimationFrame(update);
  }

  const content = new MutationObserver(schedule);
  content.observe(document.body, { childList: true, subtree: true });
  const layout = new ResizeObserver(schedule);
  layout.observe(document.body);
  window.addEventListener('scroll', schedule, { passive: true });
  window.addEventListener('resize', schedule);
  schedule();
  return () => {
    content.disconnect();
    layout.disconnect();
    window.removeEventListener('scroll', schedule);
    window.removeEventListener('resize', schedule);
    cancelAnimationFrame(frame);
  };
}

export default { render };
