# Seungyeol Ryu portfolio

An English portfolio and a Typst CV built from the same records. The site is published at [wintenboy.com](https://wintenboy.com/).

## Update the portfolio

Follow [DESIGN.md](DESIGN.md) for writing, visual tokens, motion, Skills Park data and release checks.

1. Edit `content/profile.json` for shared records. Use one record per course. Set `featured` to `true` to include a research entry on Research. The CV lists every research entry, so keep the source public and publication-ready.
2. Edit the English sections of `content/details.json` for long-form copy. Match each detail to its route slug. Preserve roles, dates, technical terms and source claims.
3. Run `python tools/build.py --site-only` with Python 3.10+ to regenerate the site. Run `python tools/build.py` with Typst 0.15.1 to rebuild the PDF too. If Typst is outside PATH, pass its path with `--typst`.
4. Preview with `python -m http.server 8000 --directory docs`. Review the home page and affected details at desktop and mobile widths before committing the source and generated files.

`site/reference/home.html` defines the homepage, `docs/assets/home.css` styles it, and `docs/assets/portfolio-theme.css` holds the shared colors. The build generates search metadata, `robots.txt`, and `sitemap.xml` for the live routes. `cv/cv.typ` controls the PDF layout.

For a project, `summary` is the short entry used in the project list and CV. `case_study` provides the detail page's metadata description. Put the screenshot or figure in `docs/assets/projects/` and record its `file`, pixel `width` and `height`, and `alt` description under `visual`. Describe its source in `caption`.

For a patent, use `name` for the homepage label and copy `title` from the patent document. The patent index, detail page, and English CV use the full title.

Mentoring entries live in `content/profile.json` and appear in the CV. Add an `id` and matching entry in `content/details.json` to publish a mentoring case on Teaching. Store its logo in `docs/assets/canvas-logos/`.

## Skills Park

Add a skill to `content/skills.json` with a `name` and an `icon` filename. Place the image in `docs/assets/skills/`. The park includes every skill and the homepage previews the first eight. Use `district` to assign a home district and `description` for the skill's dialogue. Unassigned skills roam around the Observatory. A skill with `festivalVisit` starts at those local coordinates in Festival Plaza, visits a ride, then walks home.

To give a skill custom artwork, set `sprite.file` to a transparent PNG in the same folder. For a vertical strip of equal-sized frames, also set `sprite.frames`. The icon becomes the character when a skill has no custom sprite.

The district grid, art, mission steps, and attraction positions are recorded in `content/skills-park.json`. Districts use local coordinates on a 1536 × 1024 tile. Adjacent tiles connect along the central axes. Keep mission positions and attraction stops on walkable paths. New districts can use the default perimeter loop and crosswalk or set `loop` to false for the central crosswalk only. Residents roam between their district stations and the festival rides. The visitor discovers skills and earns stamps by approaching them. Progress is stored in the visitor's browser.

Run `python tools/build.py --site-only` after editing either data file.

## GitHub Pages

GitHub Pages publishes from `/docs` on the `main` branch of `wintenboy/wintenboy.github.io`. Keep records meant for public release in this repository.
