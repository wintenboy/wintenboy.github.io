# Wintenboy design guide

Wintenboy is Seungyeol Ryu’s English-language portfolio. The view opens on a bright field station. Inside the widgets, a rolling line, a lab bench and a researcher at a keyboard show what the work looks like. The owl leads to small interactions. A reader should still be able to find a paper, its abstract or the CV without playing.

## Writing for a reader in a hurry

Start with the question or the work you did. Describe the input, what changed and what you measured. Give the reader one useful fact to remember from each paragraph. Use first person for a personal contribution and “we” for a team result. Keep a project goal distinct from the outcome.

Use the following examples when editing `content/details.json`.

| Context | Example | Reason |
| --- | --- | --- |
| A research question | 🔎 How can a detector learn when a few training images already contain defects? | A clear question gives the reader a way into the method. |
| A method | The detector assigned **one anomaly score per image**. | The short phrase makes the unit of prediction clear. |
| Mentoring | Both mentees received **Excellence Awards**. | The result belongs to the mentees. |
| Education | 🏆 Honors or 🎓 Certifications | The heading still works if the icon is hidden. |

- Choose one short phrase per useful paragraph at most. Many paragraphs need none. Prefer a contribution, a concrete result or a technical distinction. Avoid bolding whole sentences.
- Wrap a phrase in two asterisks on each side, as in `**one anomaly score per image**`. The renderer escapes HTML before it adds semantic `strong.copy-highlight`. The sage stroke occupies the lower part of each line. Weight and color still distinguish the words if the background disappears.
- Use at most one opening emoji in a section, only where it helps scanning. The introductory symbols 🔎, 🏆 and 🎓 followed by a space are decorative and hidden from screen readers. Follow them with complete text. Keep technical paragraphs, navigation, paper titles, author lists, abstracts, identifiers and CV fields plain.
- Keep headings, shared summaries, link text and search metadata free of markup. The short biography, links and facts live in `content/profile.json`. Preserve official capitalization such as PyTorch, SK hynix and UNNEST.
- Publish released work and delivered presentations. Keep manuscripts in review out of the public data source. The CV reads the entire research list. The web index reads entries marked `featured`. Put first-author articles ahead of co-authored articles, then talks by year. Retain the author order and spelling in each citation. Copy volume, pages and DOI only from verified records.

## Visual language

Use the properties in [portfolio-theme.css](docs/assets/portfolio-theme.css) for shared UI. The palette runs from mint sky to warm paper, with deep green type and a thin sage outline. The cards have opaque faces and a low base shadow. Keep text on quiet areas of the landscape.

| Purpose | CSS property | Current value |
| --- | --- | --- |
| Page and panel | `--portfolio-paper`, `--portfolio-panel` | `#f8f8f4`, `#fcfcf8` |
| Title and copy | `--portfolio-ink`, `--portfolio-copy` | `#213629`, `#324538` |
| Secondary text | `--portfolio-muted` | `#4e6154` |
| Links and hover | `--portfolio-link`, `--portfolio-link-hover` | `#3d674d`, `#173c2b` |
| Focus and rule | `--portfolio-focus`, `--portfolio-line` | `#507459`, `#d6ded3` |
| Ivory, sky and sage cards | `--widget-face`, `--widget-sky`, `--widget-sage` | `#fbfcf2`, `#eaf6f4`, `#e9f3e5` |
| Inset stroke and base | `--widget-stroke`, `--widget-base` | `#adc4b1`, `#bdcfb9` |
| Corner and depth | `--widget-radius`, `--widget-frame` | 18px radius, 1px inset, 3px base |
| Copy emphasis | `.copy-highlight` | `#c8e4b9`, 54–94% of line height |

Use the local Nunito variable face at weights 400–800 for UI and display text. The games get their retro feel from pixel art. Keep the type readable. Home card titles start at 26px with 1.06 line height. Research card titles scale from 20 to 22px with 1.18 line height. Use 700 for headings. Preserve the PDF’s separate New Computer Modern print style.

## Layout and interactions

- **Shared header** — Use `render_portfolio_header` on the same centered rail across routes. Its maximum width is 894px, with 16–24px side gutters. Keep Home, Canvas, Work, Education, Research, Patents and Teaching in order. The row accepts clicks, touch and horizontal dragging. Preserve real links, the active state and keyboard focus. The CV link stays separate. On narrow screens scroll the strip to reveal the active tab.
- **Home** — Keep the introduction, portrait, egg and owl, inline arcade game, and nine text-bearing or media widgets. Keep GitHub beside About me. Leave both pet loops among the other widgets without a pet heading or playback controls. Keep the heading and explanatory copy on information cards. The existing arrangements change at 640 and 1100px. Check the tallest chip stack against the image below it.
- **Widgets** — Hold a widget for 460ms to edit, drag to reorder and choose Small, Wide or Large. Preserve stable IDs and the per-route browser layout key. Keep the default layout usable before scripts run. No permanent edit toolbar, dashed guides or glass effects.
- **Canvas** — Use the full viewport, with a transparent board and casually rotated artwork. Keep the first paint aligned with the hydrated tiles. Retain keyboard move, resize, rotate and Space-pan support. Keep institutions and company marks clear at every scale.
- **Work** — Use the same scene and copy in the card, case dialog and direct project route. Explain personal responsibility and timeline before the technical detail.
- **Education, Research, Patents and Teaching** — Use a 12px grid gap. Keep the 16∶9 research covers aligned and actions at the bottom. The default research list uses two equal columns and a single column through 540px. Read overview opens the journal abstract when available. Preserve author roles, inventor lists, school and employer marks, and separate DSS cohort entries.
- **Accessibility** — Keep focus rings and plain text labels, including for the small map targets. Decorative images have empty alt text. Describe meaningful illustrations once. Do not communicate status with color alone. Respect reduced motion for nonessential movement and preserve a usable first frame.

## Animation and artwork

Use distinct actions in each scene. The inspection beam travels over the sample, the furnace throws sparks and the pond ripples. Keep the camera stable. Preserve faces, logos, type and image edges. The existing pet and desk animations stay in animated WebP. Portraits and identity marks remain still.

The WebP plates in `docs/assets/portfolio-art/retro/`, `docs/assets/portfolio-art/` and `docs/assets/skills/` remain the sources for previews. The renderer layers original pixel drawings onto each plate and encodes a looping GIF at 8 frames per second. A scene takes 32 frames, the landscape 48. Draw to the same coordinate system as the other scenes and check the crops at phone and card widths. Keep large areas stationary for efficient encoding.

The new [2023 conference cover](docs/assets/portfolio-art/retro/kiie.gif) uses an original [plate](docs/assets/portfolio-art/retro/kiie.webp) from built-in ImageGen. The generation prompt was

> Wide 16:9, sunny retro pixel art for an academic portfolio. On a mint lab bench, a large brass magnifying lens reveals a tiny hairline defect in one of several dark blue-gray ceramic sample tiles. Spring hills and pink blossoms beyond the lab window. Crisp 16-bit pixel clusters, cel shading, warm ivory light, clear silhouettes for a small thumbnail. Center the lens and sample. No people, text, letters, borders or overlays.

## Skills Park

The owl explores six connected districts. Each skill has a resident whose description explains how the tool is used. The rides, residents and scenery run independently. Players can click paths, use WASD or arrows, drag the map, greet or move skill characters, and follow links from the bag and journal. Do not add start buttons or forced tutorials.

| Change | Source and invariant |
| --- | --- |
| Skill | Add one entry in `content/skills.json` with name, icon, description, district and sprite. Home shows the first eight, the journal and CV use all entries. |
| New character | Keep a 24px silhouette legible at game scale. A separate walk strip uses idle, left foot, right foot and greeting frames stacked vertically. Preserve transparent edges. |
| Park | `content/skills-park.json` defines the grid, attractions and stations. Map coordinates are local to a 1536 × 1024 tile. Keep stops on the path graph. |
| Neighbor | In `content/village.json` give a neighbor a stable ID, route, gift and ordered requests. Each request has an item ID, request line and response. Asking costs nothing. Handing over the item advances the request once. |
| Fishing and gathering | Give each item a reachable source. A fish has a size range. A spot has a visual location and a walkable stop. The float, splash, exclamation and text distinguish waiting from a bite. Tapping or pressing Space reels in. Gathering spots recover after 30 seconds. |
| Progress | Preserve the independent skill journal and village save keys. Store item counts, catch records, availability and friendship by ID. Keep a previous snapshot, reject newer schemas and show a notice if saves fail. Save no personal information. |

## Build and review

Run these commands at the repository root. The first two are needed only after changing artwork. Supply an FFmpeg executable path as the first argument if it is outside PATH. The loop renderer also accepts one scene name as the second argument.

```sh
node tools/render-loops.mjs
node tools/render-residents.mjs
node --experimental-default-type=module --test tools/village.test.mjs
python tools/build.py --typst typst
git diff --check
```

1. Compare English pages and both rendered PDF pages with the underlying records. Confirm that metadata and abstracts contain no formatting markers.
2. Check Home, Canvas, Work and academic routes at 320, 390, 658 and 1280px. Check the tab slider, widget hold, image loading, title wrapping and keyboard focus.
3. Decode the loops and compare frames across the cycle. Confirm that the default artwork plays immediately, including after navigation.
4. Test pond and pier catches, early and missed bites, harvesting, handover and restoration on desktop and touch. Revisit a skill and a ride to check the original journal.
5. GitHub Pages serves `docs/` from `main`. Commit the generated files with their sources. After deployment, compare the public files to the release commit.
