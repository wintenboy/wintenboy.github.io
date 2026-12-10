# Portfolio Liquid Glass

`vendor/` contains `GlassLayer`, `GlassLens`, their renderer, and their DOM snapshot helper from
[bilalgursen/liquid-glass at 476bd84](https://github.com/bilalgursen/liquid-glass/tree/476bd84cf60d344ce76c76625bfde2ece43bfe4b/src/components/liquid-glass).
The MIT license accompanies the source. The portfolio extends GlassLens to use
native links, scroll the tab rail when a drag reaches its edges, and render the
same spring geometry as a DOM lens when WebGL2 is unavailable.

`portfolio-glass.jsx` mounts decorative glass underneath the existing HTML.
`portfolio-toolbar.jsx` attaches the lens to the shared Astro navigation and
moves the highlight with the next route. Route swaps persist the scroll viewport
and its toolbar while remounting the page-specific decorations. Widget faces use
the clear material with bezel refraction. CSS draws their initial and non-WebGL
appearance.

Rebuild the checked-in browser bundle from this directory with
`npm ci --ignore-scripts` and `npm run build`. The normal Python site build
continues to use the checked-in bundle.

## Wallpaper

The built-in image generation tool produced the artwork in
`docs/assets/portfolio-art/sage-glass-wallpaper.webp`.

> Photoreal material-study wallpaper for an industrial AI research portfolio, landscape 3:2. Macro studio photograph of large overlapping frosted laboratory glass sheets casting soft refracted ribbons of light onto satin-brushed steel. Pale mineral sage in the upper left and blue-green steel in the lower right, a little warm pearl daylight, thin luminous curved edges and believable optical depth. Let two broad diagonal glass edges enter from the outside margins and leave the central 65 percent softly lit and low contrast so dark website text remains readable, even in a portrait crop. Refined, tactile, quietly striking. Full bleed, no objects in the center, no text, logos, graphics, interface, pattern grid, or dark vignette.
