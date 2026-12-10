import { createPortal } from 'react-dom';
import { createRoot } from 'react-dom/client';
import { GlassLayer } from './vendor/glass-layer';

const widgets = '.tab-widgets :is(.bento-card, .academic-labs .record, .academic-notes > section)';
const navSelection = '.portfolio-nav .nav-link[aria-current]';
const cvButton = '.portfolio-header .portfolio-cv';

// The site supplies the wallpaper. The kit refracts it without sampling the
// foreground text, artwork, or other glass layers.
const foreground = '.portfolio-header, main, footer, a, dialog';
const surfaces = [
  {
    selector: widgets,
    options: {
      tint: 0.54,
      blur: 13,
      swell: false,
      optics: {
        bendMode: 'bezel',
        bendDepth: 0.22,
        refraction: 1.4,
        rimShine: 0.83,
        borderColor: '#ffffff',
        borderAlpha: 0.42,
        tintColor: '#f8fcf8',
        saturation: 1.16,
        mirror: 0,
        shadow: 0,
      },
    },
  },
  {
    selector: navSelection,
    options: {
      tint: 0.68,
      blur: 4,
      trigger: navSelection,
      optics: {
        bendMode: 'bezel',
        rimShine: 0.86,
        borderColor: '#ffffff',
        borderAlpha: 0.64,
        mirror: 0,
        shadow: 0,
      },
    },
  },
  {
    selector: cvButton,
    options: {
      material: 'tinted',
      trigger: cvButton,
      optics: { light: 0.88, shadow: 0 },
    },
  },
];

let dispose = null;

function mountGlass() {
  const body = document.body;
  if (dispose || !body.hasAttribute('data-liquid-portfolio')) return;
  if (matchMedia('(prefers-reduced-transparency: reduce)').matches) return;
  if (!window.IntersectionObserver || !window.ResizeObserver) return;

  const portalRoot = document.createElement('div');
  portalRoot.hidden = true;
  body.append(portalRoot);
  const root = createRoot(portalRoot);
  const decorations = [];

  for (const { selector, options } of surfaces) {
    for (const element of body.querySelectorAll(selector)) {
      const surface = document.createElement('span');
      surface.className = 'portfolio-glass-surface';
      surface.setAttribute('data-glass-host', '');
      surface.setAttribute('aria-hidden', 'true');
      element.append(surface);
      decorations.push({ options, surface });
    }
  }

  root.render(decorations.map(({ options, surface }, index) => (
    createPortal(<GlassLayer {...options} except={foreground} pull={false} />, surface, index)
  )));

  dispose = () => {
    root.unmount();
    for (const { surface } of decorations) surface.remove();
    portalRoot.remove();
  };
}

document.addEventListener('astro:before-swap', () => {
  dispose?.();
  dispose = null;
});
document.addEventListener('astro:page-load', mountGlass);
mountGlass();
