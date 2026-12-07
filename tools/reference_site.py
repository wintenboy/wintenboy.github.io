"""Render the reference frontend with wintenboy's English portfolio data."""

from html import escape
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
FRONTEND = ROOT / "site/reference"
SITE_URL = "https://wintenboy.com"
ART = "/assets/portfolio-art"
TOKEN = re.compile(r"@@WB_([A-Z_0-9]+)@@")
PORTFOLIO_THEME = (
    '<meta name="theme-color" content="#f8f8f4">\n'
    '  <link rel="stylesheet" href="/assets/portfolio-theme.css" data-astro-transition-persist="portfolio-theme">'
)


def substitute(template, values):
    return TOKEN.sub(lambda match: str(values[match[1]]), template)


def scholar_url(profile):
    return next(link["href"] for link in profile["links"] if link["label"] == "Google Scholar")


def artwork(name):
    return f"{ART}/{name}.webp"


def project_image(project):
    slug = project["id"]
    image = artwork(slug)
    if not (ROOT / "docs" / image.lstrip("/")).is_file():
        return artwork("projects")
    return image


def case_content(project, sections):
    def block(title, *lines):
        text = "".join(f"<p>{escape(line)}</p>" for line in lines)
        return f'<div class="case-modal__intro-block"><h3>{title}</h3>{text}</div>'

    role = block("My role", project["role"], project["organization"])
    duration = block("Timeline", project["period"])
    overview = block("Overview", project["case_study"])
    intro = (
        f'<div class="case-modal__intro-column">{role}{duration}</div>'
        f'<div class="case-modal__intro-column">{overview}</div>'
    )
    rows = []
    for heading, *paragraphs in sections:
        text = "".join(f"<p>{escape(paragraph)}</p>" for paragraph in paragraphs)
        rows.append(f'<section class="case-study-section"><h3>{escape(heading)}</h3>{text}</section>')
    return intro, "\n".join(rows)


def work_content(templates, projects, details, name):
    cards, dialogs, metadata = [], [], []
    classes = ("g-network", "fomoless", "thumbnail-grabber", "losa")
    for index, project in enumerate(projects):
        slug = project["id"]
        path = f"/work/{slug}/"
        values = {
            "SLUG": escape(slug),
            "NAME": escape(project["name"]),
            "CARD_TITLE": escape(project.get("card_title", project["name"])),
            "IMAGE": escape(project_image(project)),
            "SUMMARY": escape(project["summary"]),
            "CASE_HREF": escape(path),
            "CARD_CLASS": f"case-card--{classes[index % len(classes)]}",
        }
        cards.append(substitute(templates["case-card"], values))
        intro, body = case_content(project, details[slug])
        dialogs.append(substitute(templates["case-dialog"], {
            **values,
            "CLOSE_LABEL": "Close case study",
            "CASE_INTRO": intro,
            "CASE_BODY": body,
        }))
        metadata.append({
            "slug": slug,
            "title": f'{project["name"]} | {name}',
            "description": project["summary"],
            "canonical": SITE_URL + path,
        })
    return {
        "CARDS": "\n".join(cards),
        "DIALOGS": "\n".join(dialogs),
        "CASE_METADATA": escape(json.dumps(metadata, ensure_ascii=False)),
    }, metadata


def canvas_tile_markup(tile):
    style = (
        f"left:{tile['initialX']}px;top:{tile['initialY']}px;"
        f"width:{tile['width']}px;height:{tile['height']}px;z-index:{tile['zIndex']};"
        f"transform:translate3d(-50%, 0, 0) rotate({tile['rotation']}deg)"
    )
    # Match the component's initial image window before its observer loads lower tiles.
    eager = tile["initialY"] < 820 and abs(tile["initialX"]) < 760
    image = ""
    if eager:
        image = (
            f'<img alt="" decoding="sync" draggable="false" fetchpriority="high" height="{tile["height"]}" '
            f'loading="eager" src="{escape(tile["src"])}" width="{tile["width"]}"/>'
        )
    handles = "".join(
        f'<span aria-hidden="true" class="{base}{modifier} {base}--{corner}"></span>'
        for base, modifier in (("canvas-handle", " canvas-handle--resize"), ("canvas-rotate-zone", ""))
        for corner in ("nw", "ne", "sw", "se")
    )
    return (
        f'<div aria-describedby="canvas-keyboard-instructions" aria-label="{escape(tile["alt"])}" '
        f'class="draggable-image{" has-image" if eager else ""}" data-canvas-image-id="{escape(tile["id"])}" '
        f'role="group" style="{style}" tabindex="0">{image}{handles}</div>'
    )


def canvas_art():
    tiles = json.loads((FRONTEND / "canvas-props.json").read_text(encoding="utf-8"))
    for layer, tile in enumerate(tiles, start=1):
        tile["zIndex"] = layer
    # Astro serializes arrays as type 1 and scalar and object entries as type 0.
    entries = [[0, {key: [0, value] for key, value in tile.items()}] for tile in tiles]
    props = {"images": [1, entries]}
    height = max(1280, max(tile["initialY"] + tile["height"] for tile in tiles) + 90)
    tablet_height = max(1120, int(height * .78 + .5))
    mobile_height = max(1180, int(height * .56 + .5))
    return {
        "CANVAS_TILES": "".join(canvas_tile_markup(tile) for tile in tiles),
        "CANVAS_STAGE_STYLE": (
            "--canvas-desktop-scale:1;"
            f"--canvas-stage-height-desktop:{height}px;"
            f"--canvas-stage-height-tablet:{tablet_height}px;"
            f"--canvas-stage-height-mobile:{mobile_height}px"
        ),
        "CANVAS_PROPS": escape(json.dumps(props, ensure_ascii=False, separators=(",", ":"))),
    }


def render_portfolio_header(route):
    destinations = (
        ("", "Home"),
        ("canvas", "Canvas"),
        ("work", "Work"),
        ("education", "Education"),
        ("research", "Research"),
        ("patents", "Patents"),
        ("teaching", "Teaching"),
    )
    section = route.split("/", 1)[0]
    links = []
    for slug, label in destinations:
        href = f"/{slug}/" if slug else "/"
        current = ""
        if slug == section:
            page = "page" if slug == route else "location"
            current = f' aria-current="{page}"'
        links.append(f'<a class="nav-link" href="{href}"{current}>{label}</a>')

    return (
        '<header class="site-header portfolio-header" aria-label="Primary navigation">'
        '<div class="site-header__inner"><nav class="nav-pill portfolio-nav" aria-label="Portfolio pages">'
        + "".join(links)
        + '</nav><a class="download-cv portfolio-cv" href="/cv/seungyeol-ryu-cv.pdf"'
        ' download="Seungyeol-Ryu-CV.pdf" aria-label="Download CV as PDF">'
        '<span class="portfolio-cv__verb">Download&nbsp;</span>CV</a></div></header>'
    )


def render_reference_site(profile, details):
    keys = ("home", "canvas", "work", "case-card", "case-dialog", "skills-park")
    templates = {key: (FRONTEND / f"{key}.html").read_text(encoding="utf-8") for key in keys}
    name = profile["name"]
    projects = profile["projects"]
    current = next(iter(profile["professional_experience"]), {})
    contact = current.get("href") or next(iter(profile["links"]), {}).get("href") or "/education/"
    catalog = json.loads((ROOT / "content/skills.json").read_text(encoding="utf-8"))
    park = json.loads((ROOT / "content/skills-park.json").read_text(encoding="utf-8"))
    park_data = json.dumps({
        "catalog": catalog,
        "map": {key: park[key] for key in ("width", "height", "trails")},
    }, ensure_ascii=False).replace("<", "\\u003c")
    skills = []
    for skill in catalog["skills"][:8]:
        label = escape(skill["name"])
        icon = escape(skill["icon"])
        if "href" in skill:
            caption = f'<a class="skill-chip__name" href="{escape(skill["href"])}">{label}</a>'
        else:
            caption = f'<span class="skill-chip__name">{label}</span>'
        skills.append(
            '<li class="skill-chip"><span class="skill-chip__tile">'
            f'<img src="/assets/skills/{icon}" alt="" width="24" height="24">'
            f'</span>{caption}</li>'
        )
    common = {
        "LANG": "en",
        "NAME": escape(name),
        "CANVAS": "/canvas/",
        "WORK": "/work/",
        "EDUCATION": "/education/",
        "RESEARCH": "/research/",
        "PORTRAIT": "/assets/portrait.webp",
        "CANVAS_LABEL": "Explore Canvas",
        "INTRO": f'<span class="hero-greeting">Hello, I’m</span> <span class="hero-full-name">{escape(name)}</span>',
        "INTRO_LINE_MARKUP": "<p>I research and build<br>industrial AI systems</p>",
        "STATUS": "Research &amp; projects",
        "KNIGHTS_COPY": "Take a look around the portfolio.",
        "CONTACT": escape(contact),
        "CONTACT_LABEL": "Visit the UNNEST website",
        "EXPERIENCE": escape(profile["university"]),
        "EXPERIENCE_NOTE": escape(profile["role"]),
        "EXPERIENCE_IMG": "/assets/canvas-logos/yonsei.png",
        "PROJECT_NOTE": "Projects across industrial data and applied AI.",
        "PROJECT_IMG": artwork("projects"),
        "TOPICS_TITLE": "Research areas",
        "TOPICS_IMG": artwork("topics"),
        "TOPIC_CHIPS": "".join(f'<span class="industry-chip">{escape(topic)}</span>' for topic in profile.get("topics", [])),
        "SKILL_ITEMS": "".join(skills),
        "PARK_IMAGE": escape(park["image"]),
        "PARK_WIDTH": park["width"],
        "PARK_HEIGHT": park["height"],
        "PARK_DATA": park_data,
        "GOOGLE_SCHOLAR": escape(scholar_url(profile)),
        "RESEARCH_NOTE": "Publications and conference presentations.",
        "RESEARCH_IMG": artwork("research"),
        "RESEARCH_TITLE": "Research record",
        "PLAYLIST_IMG": artwork("record"),
        "WORK_TITLE": "Selected work",
        "WORK_INTRO": "A closer look at my projects in industrial data and applied AI.",
    }
    common.update(canvas_art())
    work, cases = work_content(templates, projects, details, name)
    work_title = f"Selected work | {name}"
    common.update(work, WORK_PAGE_TITLE=escape(work_title), WORK_DESCRIPTION=escape(common["WORK_INTRO"]),
                  WORK_CANONICAL=SITE_URL + "/work/")

    def page(template, route, title, description):
        url = "/" + (route + "/" if route else "")
        source = substitute(templates[template], {
            **common,
            "PAGE_TITLE": escape(title),
            "DESCRIPTION": escape(description),
            "CANONICAL": SITE_URL + url,
            "PORTFOLIO_HEADER": render_portfolio_header(route),
            "PORTFOLIO_THEME": PORTFOLIO_THEME,
        })
        if template == "home":
            style = '<style>.hero-actions .fight-button{text-decoration:none}.hero-avatar{object-fit:cover;object-position:center 24%}</style>'
            source = source.replace("</head>", style + "</head>", 1)
        return source.rstrip() + "\n"

    pages = {
        "": page("home", "", name, profile["bio"]),
        "canvas": page("canvas", "canvas", f"Canvas | {name}", profile["bio"]),
        "work": page("work", "work", work_title, common["WORK_INTRO"]),
        "skills": page("skills-park", "skills", f"Skills Park | {name}", "An interactive 2D pixel park."),
    }
    for item in cases:
        route = "work/" + item["slug"]
        pages[route] = page("work", route, item["title"], item["description"])
    return pages
