# Portfolio Liquid Glass

`vendor/` contains `GlassLayer`, its renderer, and its DOM snapshot helper from
[bilalgursen/liquid-glass at 476bd84](https://github.com/bilalgursen/liquid-glass/tree/476bd84cf60d344ce76c76625bfde2ece43bfe4b/src/components/liquid-glass).
The upstream files and MIT license are copied verbatim.

`portfolio-glass.jsx` mounts decorative glass underneath the existing HTML.
The portfolio CSS supplies the wallpaper and a first-paint and non-WebGL
fallback. Astro page swaps dispose the decorations and mount them on the next
themed page.

Rebuild the checked-in browser bundle from this directory with
`npm ci --ignore-scripts` and `npm run build`. The normal Python site build
continues to use the checked-in bundle.
