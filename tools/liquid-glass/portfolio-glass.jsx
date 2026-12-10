import { createPortal } from 'react-dom';
import { createRoot } from 'react-dom/client';
import { GlassLayer } from './vendor/glass-layer';
import { mountToolbar, prepareToolbar } from './portfolio-toolbar';

const widgets = '.tab-widgets :is(.bento-card, .academic-labs .record, .academic-notes > section), .home-shell .bento-card:not(.contact-card)';
const cvButton = '.portfolio-header .portfolio-cv';
const widgetGlass = {
  material: 'clear',
  tint: 0.12,
  blur: 1.25,
  swell: false,
  optics: {
    bendMode: 'bezel',
    bendDepth: 0.26,
    refraction: 2.45,
    dispersion: 0.4,
    zoom: 1.025,
    rimShine: 0.96,
    borderColor: '#ffffff',
    borderAlpha: 0.24,
    tintColor: '#f0faf3',
    saturation: 1.12,
    frostMix: 0.35,
    clearBlur: 0.12,
    clearBlurEdge: 1.25,
    inner: 0.46,
    mirror: 0.24,
    shadow: 0,
  },
};

// The site supplies the wallpaper. The kit refracts it without sampling the
// foreground text, artwork, or other glass layers.
const foreground = '.portfolio-header, main, footer, a, dialog';
const surfaces = [
  {
    selector: widgets,
    options: widgetGlass,
  },
  {
    selector: '.home-shell .contact-card',
    options: {
      ...widgetGlass,
      tint: 0.83,
      optics: { ...widgetGlass.optics, tintColor: '#16392d', borderAlpha: 0.32 },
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
  mountToolbar();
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

document.addEventListener('astro:before-preparation', (event) => prepareToolbar(event.to));
document.addEventListener('astro:before-swap', () => {
  dispose?.();
  dispose = null;
});
document.addEventListener('astro:page-load', mountGlass);
mountGlass();
