import { createPortal } from 'react-dom';
import { createRoot } from 'react-dom/client';
import { GlassLens } from './vendor/glass-lens';

const optionSelector = 'a.nav-link';
let toolbar;

function sectionPath(pathname) {
  const section = pathname.split('/')[1];
  return section && section !== 'skills' ? `/${section}/` : '/';
}

function revealLink(viewport, link) {
  const { left } = viewport.getBoundingClientRect();
  const start = left + viewport.clientLeft + 4;
  const end = start + viewport.clientWidth - 8;
  const bounds = link.getBoundingClientRect();
  if (bounds.left < start) viewport.scrollLeft += bounds.left - start;
  else if (bounds.right > end) viewport.scrollLeft += bounds.right - end;
}

function createToolbar(nav) {
  const viewport = nav.parentElement;
  const root = createRoot(document.createElement('div'));
  const links = [...nav.querySelectorAll(optionSelector)];
  const highlight = nav.querySelector('[data-glass-highlight]') ?? document.createElement('span');
  highlight.setAttribute('aria-hidden', 'true');
  highlight.setAttribute('data-glass-highlight', '');
  let selected;

  return {
    nav,
    select(url, arrived) {
      const next = links.find((link) => link.pathname === sectionPath(url.pathname));
      if (arrived) {
        for (const link of links) {
          if (link === next) link.setAttribute('aria-current', link.pathname === url.pathname ? 'page' : 'location');
          else link.removeAttribute('aria-current');
        }
        if (next) revealLink(viewport, next);
      }
      if (next === selected) return;
      selected = next;
      if (next) next.prepend(highlight);
      else highlight.remove();
      const disabled = !window.IntersectionObserver || !window.ResizeObserver;
      root.render(createPortal(
        <GlassLens
          value={next?.pathname ?? null}
          orientation="horizontal"
          optionSelector={optionSelector}
          scrollViewport={viewport}
          disabled={disabled}
        />,
        nav,
      ));
    },
    dispose() {
      root.unmount();
    },
  };
}

export function mountToolbar() {
  const nav = document.querySelector('.portfolio-nav');
  if (toolbar?.nav !== nav) {
    toolbar?.dispose();
    toolbar = nav ? createToolbar(nav) : null;
  }
  toolbar?.select(new URL(location.href), true);
}

// The server renders the current link. During a client-side navigation the
// persisted toolbar begins travelling as soon as the next URL is chosen.
export function prepareToolbar(url) {
  if (url?.origin === location.origin) toolbar?.select(url, false);
}
