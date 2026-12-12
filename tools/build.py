"""Build the GitHub Pages site and CV from the same profile data."""
import argparse
from hashlib import sha256
import json
from html import escape
from pathlib import Path
from posixpath import relpath
import shutil
from string import Template
import subprocess
from tempfile import TemporaryDirectory

from reference_site import PORTFOLIO_THEME, TAB_WIDGET_STYLE, WIDGET_EDITOR_ASSETS, artwork
from reference_site import animated_artwork, description_html, render_portfolio_header, render_reference_site, scholar_url
from seo import SITE_URL as PORTFOLIO_URL
from seo import DEFAULT_IMAGE, page_head, sitemap

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "docs"
PDF = Path("cv/seungyeol-ryu-cv.pdf")
SITE_URL = f"{PORTFOLIO_URL}/"
SECTIONS = ("education", "research", "projects", "patents", "teaching")
ENGLISH_LABELS = {
    "language_label": "Language",
    "sections_label": "Sections",
    "skip_label": "Skip to content",
    "projects_label": "Projects",
    "research_label": "Research",
    "patents_label": "Patents",
    "teaching_label": "Teaching",
    "education_label": "Education",
    "profile_label": "Education and research experience",
    "experience_label": "Research experience",
    "cv_label": "CV",
    "portrait_label": "Portrait of Seungyeol Ryu",
    "full_size_label": "View full size",
    "specimen": {
        "title": "Tracing the edge of a steel plate",
        "summary": "A schematic of how a rolling-line image becomes an input to a warping prediction.",
        "instructions": "Click or press Enter to change the step. Drag or use the arrow keys to move the plate.",
        "action": "Next analysis step",
        "project_label": "View the POSCO project",
        "steps": [
            ["Rolling-line image", "Start with a frame showing the steel plate."],
            ["Lower contour", "Trace the plate’s lower edge to describe its shape."],
            ["Warping prediction", "Use the extracted shape to help forecast warping two passes ahead."],
        ],
    },
    "top_label": "Back to top",
    "patent_record_label": "Patent record",
    "co_inventor_label": "Co-inventor",
    "view_all": {
        "education": "View education and experience",
        "research": "View all research",
        "projects": "View all projects",
        "patents": "View all patents",
        "teaching": "View all courses",
    },
}
TRANSLATION_KEYS = {
    "professional_experience": "name",
    "research": "href",
    "patents": "number",
    "projects": "id",
    "teaching": "code",
    "education": "name",
    "experience": "name",
}


def anchor(label, href):
    return f'<a href="{escape(href)}">{escape(label)}</a>'


def record(title, date, metadata, summary="", source_link="", detail_link=""):
    paragraphs = [f'<p class="metadata">{escape(metadata)}</p>']
    if summary:
        paragraphs.append(f'<p class="summary">{escape(summary)}</p>')
    if source_link:
        paragraphs.append(f'<p class="source-link">{source_link}</p>')
    details = "\n            ".join(paragraphs)
    heading = anchor(title, detail_link) if detail_link else escape(title)
    level = "h2" if detail_link else "h3"
    return f'''<li class="record">
          <{level}>{heading}</{level}>
          <p class="record-date">{escape(date)}</p>
          <div class="record-details">
            {details}
          </div>
        </li>'''


def project_figure(visual, caption, alt, prefix, full_size):
    file = Path("assets/projects") / Path(visual["file"]).name
    if not (SITE / file).is_file():
        raise FileNotFoundError(SITE / file)
    href = escape(prefix + file.as_posix())
    src = href
    load = 'loading="lazy"'
    if filename := visual.get("preview_file"):
        preview_file = file.with_name(Path(filename).name)
        if not (SITE / preview_file).is_file():
            raise FileNotFoundError(SITE / preview_file)
        src = escape(prefix + preview_file.as_posix())
        load = 'fetchpriority="high"'
    width, height = int(visual["width"]), int(visual["height"])
    preview = f' data-preview="{escape(visual["preview"])}"' if visual.get("preview") else ""
    return f'''
          <figure class="project-figure">
            <a class="project-visual" href="{href}"{preview}>
              <img src="{src}" alt="{escape(alt)}" width="{width}" height="{height}" {load} decoding="async">
              <span class="project-visual-action">{escape(full_size)}</span>
            </a>
            <figcaption>{escape(caption)}</figcaption>
          </figure>'''


def project_visual(item):
    if visual := item.get("visual"):
        if filename := item.get("visual_file"):
            return {**visual, "file": filename}
        return visual
    return None


def figure_for(item, prefix, full_size):
    if visual := project_visual(item):
        alt = item.get("visual_alt", visual["alt"])
        return project_figure(visual, item["caption"], alt, prefix, full_size)
    return ""


def project_record(item, href, prefix):
    metadata = f'{item["role"]}, {item["organization"]}'
    cover = ""
    if visual := project_visual(item):
        filename = visual.get("preview_file", visual["file"])
        asset = Path("assets/projects") / Path(filename).name
        if not (SITE / asset).is_file():
            raise FileNotFoundError(SITE / asset)
        kind = escape(visual.get("preview", ""))
        cover = f'''<div class="project-cover" data-preview="{kind}">
            <img src="{escape(prefix + asset.as_posix())}" alt="" loading="lazy" decoding="async">
          </div>'''
    return f'''<li class="project"><a class="project-card" href="{escape(href)}">{cover}
          <div class="project-copy">
            <p class="metadata">{escape(metadata)}</p>
            <h2>{escape(item["name"])}</h2>
            <p class="project-date">{escape(item["period"])}</p>
            <p class="summary">{escape(item["summary"])}</p>
          </div>
        </a></li>'''


def entry_info(section, item, labels):
    if section == "research":
        meta = " · ".join((item["venue"], item["details"], item["role"]))
        reference = anchor(item["link_label"], item["href"]) if item["href"] else ""
        return item["title"], item["year"], meta, item["summary"], reference
    if section == "patents":
        meta = " · ".join((item["status"], item["number"], labels["co_inventor_label"]))
        reference = anchor(item.get("link_label", labels["patent_record_label"]), item["href"])
        return item["title"], item["period"], meta, "", reference
    if section == "teaching":
        title = f'{item["name"]} ({item["code"]})'
        return title, item["period"], f'{item["role"]}, {item["institution"]}', "", ""
    source = item.get("source")
    link = anchor(item.get("source_label", source["label"]), source["href"]) if source else ""
    return item["name"], item["period"], f'{item["role"]}, {item["organization"]}', item["case_study"], link


def timeline(items):
    return "\n".join(record(item["name"], item["period"], item["detail"]) for item in items)


def current_role(item, korean):
    name = anchor(item["name"], item["href"]) if item.get("href") else escape(item["name"])
    detail = escape(item["detail"])
    return f"<li>{name} {detail}</li>" if korean else f"<li>{detail} at {name}</li>"


def translate_profile(profile, translation):
    localized = {**profile, **translation["profile"]}
    for section, key in TRANSLATION_KEYS.items():
        overrides = translation.get(section, {})
        localized[section] = [
            {**item, **overrides.get(item.get(key), {})} for item in profile[section]
        ]
    return localized


def asset_version():
    digest = sha256()
    for file in ("site.css", "projects.css", "site.js"):
        digest.update((SITE / "assets" / file).read_bytes())
    return digest.hexdigest()[:12]


def page_path(language, route=""):
    root = Path("ko") if language == "ko" else Path()
    return root / route / "index.html"


def page_link(page, language, route=""):
    return relpath(page_path(language, route).as_posix(), page.parent.as_posix())


def page_url(language, route):
    parts = (["ko"] if language == "ko" else []) + ([route] if route else [])
    return SITE_URL + ("/".join(parts) + "/" if parts else "")


def render_shell(template, profile, labels, language, version, route, title, description, body):
    page = page_path(language, route)
    section = route.split("/")[0]
    navigation = []
    for name in SECTIONS:
        current = ""
        if section == name:
            current = ' aria-current="page"' if route == name else ' aria-current="location"'
        href = escape(page_link(page, language, name))
        navigation.append(f'<a href="{href}"{current}>{escape(labels[name + "_label"])}</a>')
    return template.substitute(
        language=language,
        asset_prefix="../" * len(page.parent.parts),
        asset_version=version,
        english_path=escape(page_link(page, "en", route)),
        korean_path=escape(page_link(page, "ko", route)),
        english_url=page_url("en", route),
        korean_url=page_url("ko", route),
        english_current=' aria-current="page"' if language == "en" else "",
        korean_current=' aria-current="page"' if language == "ko" else "",
        page_title=escape(title),
        display_name=escape(profile["korean_name"] if language == "ko" else profile["name"]),
        home_href=escape("#top" if not route else page_link(page, language)),
        navigation="\n        ".join(navigation),
        description=escape(description),
        body=body,
        **{key: escape(labels[key]) for key in ("skip_label", "language_label", "sections_label", "top_label")},
    )


def section_items(profile, section):
    if section == "research":
        return [item for item in profile[section] if item["featured"]]
    return profile[section]


def render_index(profile, labels, language):
    page = page_path(language)
    blocks = []
    for section in ("research", "projects", "education", "patents", "teaching"):
        section_href = page_link(page, language, section)
        title = labels["profile_label"] if section == "education" else labels[section + "_label"]
        items = section_items(profile, section)
        previews = []
        for item in items[:3]:
            if section == "education":
                heading = f'<strong>{escape(item["name"])}</strong>'
                meta = item["detail"]
            else:
                name, date, meta, _, _ = entry_info(section, item, labels)
                if section == "research":
                    meta = f'{item["venue"]} · {item["role"]}'
                elif section == "patents":
                    name = item["name"]
                elif section == "teaching":
                    meta = date
                heading = anchor(name, page_link(page, language, f'{section}/{item["id"]}'))
            previews.append(f'<li>{heading}<p>{escape(meta)}</p></li>')
        anchor_id = "profile" if section == "education" else section
        list_id = ' id="experience"' if section == "education" else ""
        view_all = (
            f'<p class="index-more">{anchor(labels["view_all"][section], section_href)}</p>'
            if len(items) > len(previews) else ""
        )
        blocks.append(f'''<section id="{anchor_id}" class="content-section" aria-labelledby="{anchor_id}-title">
      <h2 id="{anchor_id}-title"><a href="{section_href}">{escape(title)}</a></h2>
      <ul class="index-list"{list_id}>{"".join(previews)}</ul>{view_all}
    </section>''')
    return "\n    ".join(blocks)


def render_specimen(template, profile, labels, language):
    if not any(item["id"] == "posco" for item in profile["projects"]):
        return ""
    copy = labels["specimen"]
    steps = []
    for index, (name, note) in enumerate(copy["steps"]):
        hidden = " hidden" if index else ""
        steps.append(f'<p{hidden}><strong>{escape(name)}</strong> {escape(note)}</p>')
    return template.substitute(
        **{key: escape(value) for key, value in copy.items() if key != "steps"},
        project_href=escape(page_link(page_path(language), language, "projects/posco")),
        steps="\n      ".join(steps),
    )


def render_home(template, profile, labels, language, specimen):
    korean = language == "ko"
    social_links = "\n".join(anchor(item["label"], item["href"]) for item in profile["links"])
    current_roles = [
        current_role(item, korean)
        for item in profile["professional_experience"]
        if item["period"] == "Present"
    ]
    academic_role = (f'{profile["university"]} {profile["role"]}' if korean
                     else f'{profile["role"]} at {profile["university"]}')
    current_roles.append(f'<li>{escape(academic_role)}</li>')
    name = profile["korean_name"] if korean else profile["name"]
    return template.substitute(
        asset_prefix="../" if korean else "",
        name=escape(name),
        current_roles="\n".join(current_roles),
        bio=escape(profile["bio"]),
        social_links=social_links,
        cv_label=escape(labels["cv_label"]),
        portrait_label=escape(labels["portrait_label"]),
        specimen=render_specimen(specimen, profile, labels, language),
        index=render_index(profile, labels, language),
    )


def article_sections(sections):
    parts = []
    for heading, *paragraphs in sections:
        content = "".join(f"<p>{description_html(p)}</p>" for p in paragraphs)
        parts.append(f'<section><h2>{escape(heading)}</h2>{content}</section>')
    return "\n".join(parts)


def route_heading(title, meta="", reference="", back=""):
    meta_html = f'<p class="metadata">{escape(meta)}</p>' if meta else ""
    ref_html = f'<p class="source-link">{reference}</p>' if reference else ""
    return f'<header class="route-heading">{back}<h1>{escape(title)}</h1>{meta_html}{ref_html}</header>'


def render_education(profile, labels, details):
    template = Template((ROOT / "site/education.template.html").read_text(encoding="utf-8"))
    logos = {
        "Yonsei University": "yonsei.png",
        "The Catholic University of Korea": "catholic.png",
    }
    degrees = []
    for entry in profile["education"]:
        mark = logos.get(entry["name"])
        logo = f'<img class="academic-mark" src="/assets/canvas-logos/{mark}" alt="">' if mark else ""
        facts = []
        if entry.get("gpa"):
            facts.append(f'<span>GPA <strong>{escape(entry["gpa"])}</strong></span>')
        if entry.get("advisor"):
            facts.append(f'<span>Advisor <strong>{escape(entry["advisor"])}</strong></span>')
        metadata = f'<p class="degree-facts">{"".join(facts)}</p>' if facts else ""
        degrees.append(
            f'<li class="academic-degree bento-card" data-widget="{escape(entry["name"])}"><p class="academic-period">{escape(entry["period"])}</p>'
            f'{logo}<h2>{escape(entry["name"])}</h2>'
            f'<p class="academic-program">{escape(entry["detail"])}</p>{metadata}</li>'
        )
    credentials = []
    for key, heading, symbol in (("recognition", "Honors", "🏆"), ("certifications", "Certifications", "🎓")):
        entries = []
        for item in profile[key]:
            note = item["detail"]
            if item.get("distinction"):
                note += " · " + item["distinction"]
            entries.append(record(item["name"], item["period"], note))
        credentials.append(
            f'<section class="academic-experience" id="{key}" aria-labelledby="{key}-title">'
            f'<h2 id="{key}-title"><span aria-hidden="true">{symbol}</span> {heading}</h2>'
            f'<ul class="academic-labs" role="list" data-widget-grid="{key}">{"".join(entries)}</ul></section>'
        )
    return template.substitute(
        seo=page_head(
            profile["name"], "education", f'Education | {profile["name"]}',
            f'{profile["name"]}’s education at Yonsei University and The Catholic University of Korea, and graduate research experience.',
        ),
        portfolio_header=render_portfolio_header("education"),
        portfolio_theme=f"{PORTFOLIO_THEME}\n  {TAB_WIDGET_STYLE}\n  {WIDGET_EDITOR_ASSETS}",
        degrees="\n".join(degrees),
        experience_title=escape(labels["experience_label"]),
        experience=timeline(profile["experience"]),
        credentials="\n    ".join(credentials),
        notes=article_sections(details["education"]),
    )


def render_academic_document(template, name, route, title, description, body, *, image=DEFAULT_IMAGE):
    section = route.split("/", 1)[0]
    related = (
        ("education", "Research experience", "/education/#experience"),
        ("research", "Research", "/research/"),
        ("work", "Projects", "/work/"),
        ("patents", "Patents", "/patents/"),
        ("teaching", "Teaching", "/teaching/"),
    )
    links = "\n      ".join(anchor(label, href) for key, label, href in related if key != section)
    tab = route == section
    styles = f"{PORTFOLIO_THEME}\n  {TAB_WIDGET_STYLE}\n  {WIDGET_EDITOR_ASSETS}" if tab else PORTFOLIO_THEME
    return template.substitute(
        seo=page_head(name, route, f"{title} | {name}", description, image=image),
        portfolio_header=render_portfolio_header(route),
        portfolio_theme=styles,
        tab_class=" tab-widgets" if tab else "",
        widget_editor=" data-widget-editor" if tab else "",
        body=body,
        related_links=links,
    )


def academic_record_mark(filename, label):
    return (
        f'<img class="academic-record__mark" src="/assets/canvas-logos/{escape(filename)}" '
        f'alt="{escape(label)}" decoding="async">'
    )


def teaching_mark(course_code):
    marks = {
        "DSS": ("sk-hynix.jpg", "SK hynix"),
        "IIE": ("yonsei.png", "Yonsei University"),
    }
    mark = marks.get(course_code.strip().upper()[:3])
    return academic_record_mark(*mark) if mark else ""


def render_mentoring(template, profile, details):
    records = []
    pages = {}
    for item in profile.get("mentoring", []):
        slug = item.get("id")
        if not slug:
            continue
        route = f"teaching/{slug}"
        heading = item.get("title", item["detail"])
        context = escape(item["detail"] if "title" in item else item["name"])
        period = escape(item["period"])
        role = escape(item["role"])
        summary = escape(item["summary"])
        outcome = item.get("outcome")
        outcome_html = (
            f'\n            <p class="mentoring-outcome"><span aria-hidden="true">🏆</span> {escape(outcome)}</p>' if outcome else ""
        )
        mark = academic_record_mark(item["logo"], item["detail"])
        records.append(f'''<li data-widget="{escape(slug)}" data-widget-name="{escape(heading)}"><article class="academic-record mentoring-record bento-card">
          <div class="academic-record__meta">{mark}<p class="academic-record__period">{period}</p></div>
          <div class="academic-record__body">
            <p class="academic-record__code">{role} · {context}</p>
            <h3>{escape(heading)}</h3>
            <p class="academic-record__caption">{summary}</p>{outcome_html}
            <div class="publication-links">{anchor("Mentoring details", f"/{route}/")}</div>
          </div>
        </article></li>''')

        title = f"{heading} mentoring"
        sections = list(details[slug])
        if outcome:
            sections.append(("Recognition", f"🏆 {outcome}"))
        body = f'''<article class="research-detail mentoring-detail">
          <a class="research-return" href="/teaching/#mentoring">← All mentoring</a>
          <header>
            <p class="publication-kind">{mark}<span>{role}</span><span>{period}</span></p>
            <h1>{escape(title)}</h1>
            <p class="publication-citation">{context} · {escape(item["host"])}</p>
            <p class="publication-summary">{summary}</p>
          </header>
          <div class="research-article-body">{article_sections(sections)}</div>
        </article>'''
        pages[route] = render_academic_document(template, profile["name"], route, title, item["summary"], body)

    if not records:
        return "", pages
    return f'''<section class="teaching-section" id="mentoring" aria-labelledby="mentoring-title">
      <h2 id="mentoring-title">Industry mentoring</h2>
      <ul class="academic-record-list" role="list" data-widget-grid="mentoring">{"".join(records)}</ul>
    </section>''', pages


def render_academic_records(template, profile, labels, details, section):
    name = profile["name"]
    title = labels[f"{section}_label"]
    patents = section == "patents"
    introduction = (
        "Patent records for review analysis, caregiver matching, and care recommendations."
        if patents else
        "Teaching assistantships at Yonsei University and industry mentoring in applied data science."
    )
    back_label = "All patents" if patents else "All courses"
    more_label = "Read overview" if patents else "Course details"
    record_heading = "h2" if patents else "h3"
    pages = {}
    records = []

    for item in section_items(profile, section):
        slug = item["id"]
        route = f"{section}/{slug}"
        heading = escape(item["name"])
        period = escape(item["period"])
        mark = ""
        if patents:
            category = escape(item["status"])
            code = escape(item["number"])
            description = item["title"]
            source = anchor(item.get("link_label", labels["patent_record_label"]), item["href"])
        else:
            category = escape(item["institution"])
            code = escape(item["code"])
            description = item["role"]
            source = ""
            mark = teaching_mark(item["code"])

        caption = escape(description)
        overview = anchor(more_label, f"/{route}/")
        category_label = f'<p>{category}</p>'
        if mark:
            category_label = f'<div class="academic-record__institution">{mark}{category_label}</div>'
        records.append(f'''<li data-widget="{escape(slug)}" data-widget-name="{heading}"><article class="academic-record bento-card">
          <div class="academic-record__meta">
            {category_label}
            <p class="academic-record__period">{period}</p>
          </div>
          <div class="academic-record__body">
            <p class="academic-record__code">{code}</p>
            <{record_heading}>{heading}</{record_heading}>
            <p class="academic-record__caption">{caption}</p>
            <div class="publication-links">{overview}{source}</div>
          </div>
        </article></li>''')

        source_link = f'\n            <div class="publication-links">{source}</div>' if source else ""
        sections = list(details[slug])
        if patents:
            sections.append(("Inventors", item["inventors"] + "."))
        body = f'''<article class="research-detail">
          <a class="research-return" href="/{section}/">← {back_label}</a>
          <header>
            <p class="publication-kind">{mark}<span>{category}</span><span>{period}</span></p>
            <h1>{heading}</h1>
            <p class="academic-record__code">{code}</p>
            <p class="publication-summary">{caption}</p>{source_link}
          </header>
          <div class="research-article-body">{article_sections(sections)}</div>
        </article>'''
        search_description = description if patents else (
            f'{name} was a teaching assistant for {item["name"]} ({item["code"]}) '
            f'at {item["institution"]} in {item["period"]}.'
        )
        pages[route] = render_academic_document(template, name, route, item["name"], search_description, body)

    records_html = f'<ul class="academic-record-list" role="list" data-widget-grid="{escape(section)}">{"".join(records)}</ul>'
    if not patents:
        mentoring, mentoring_pages = render_mentoring(template, profile, details)
        pages.update(mentoring_pages)
        records_html = f'''{mentoring}
    <section class="teaching-section" aria-labelledby="courses-title">
      <h2 id="courses-title">Courses</h2>
      {records_html}
    </section>'''

    index_body = f'''<header class="research-mast">
      <div class="research-mast__row"><h1>{escape(title)}</h1></div>
      <p class="research-deck">{escape(introduction)}</p>
    </header>
    {records_html}'''
    pages[section] = render_academic_document(template, name, section, title, introduction, index_body)
    return pages



def render_research(template, profile, details):
    covers = {
        "furnace-process-forecasting": ("furnace", "furnace"),
        "surface-defect-detection": ("record", "inspection"),
        "informs-2026": ("research", "timeseries"),
        "kiie-korms-2023": ("kiie", "anomaly"),
    }
    name = profile["name"]
    introduction = "I study how models learn from noisy industrial data and how to choose a classifier for each time series."

    pages = {}
    cards = []
    for item in section_items(profile, "research"):
        slug = item["id"]
        title = item["title"]
        route = f"research/{slug}"
        year = escape(item["year"])
        kind = (
            f'<p class="publication-kind"><span>{escape(item["type"])}</span>'
            f'<time datetime="{year}">{year}</time></p>'
        )
        citation = (
            f'<p class="publication-citation"><cite>{escape(item["venue"])}</cite>'
            f' <span>· {escape(item["details"])}</span></p>'
        )
        summary = f'<p class="publication-summary">{escape(item["summary"])}</p>' if item["summary"] else ""
        source = anchor(item["link_label"], item["href"]) if item["href"] else ""
        cover = ""
        if slug in covers:
            image, subject = covers[slug]
            cover = (
                f'\n          <div class="publication-cover publication-cover--{subject}">'
                f'<img alt="" decoding="async" src="{animated_artwork(image)}"></div>'
            )
        abstract = item.get("abstract")
        overview_href = f"/{route}/#abstract" if abstract else f"/{route}/"
        card_links = anchor("Read overview", overview_href) + source
        cards.append(f'''<li data-widget="{escape(slug)}" data-widget-name="{escape(title)}"><article class="publication-card bento-card{" has-cover" if cover else ""}">{cover}
          <div class="publication-card__text">
            {kind}
            <h2>{escape(title)}</h2>
            {citation}
            <p class="publication-credit">{escape(item["role"])}</p>
            {summary}
            <div class="publication-links">{card_links}</div>
          </div>
        </article></li>''')

        credit = f'{item["credit"]} · {item["role"]}'
        detail_links = f'\n            <div class="publication-links">{source}</div>' if source else ""
        detail_image = DEFAULT_IMAGE
        detail_cover = ""
        if slug in covers and slug in ("furnace-process-forecasting", "kiie-korms-2023"):
            alt = ("Pixel-art induction furnace and a temperature monitor" if image == "furnace"
                   else "A magnifying glass reveals a hairline crack on a sample tile")
            detail_image = (artwork(image), alt)
            height = 640 if image == "furnace" else 540
            detail_cover = f'\n          <img class="publication-detail-image" src="{animated_artwork(image)}" alt="{alt}" width="960" height="{height}">'
        abstract_section = ""
        if abstract:
            attribution = escape(abstract.get("credit", ""))
            if abstract.get("license"):
                attribution = anchor(*abstract["license"])
            if attribution:
                attribution = f'<p class="publication-abstract__credit">{attribution}</p>'
            abstract_section = f'''<section id="abstract" class="publication-abstract" aria-labelledby="abstract-title">
              <h2 id="abstract-title">Abstract</h2>
              <p>{escape(abstract["text"])}</p>
              {attribution}
            </section>'''
        detail_body = f'''<article class="research-detail">
          <a class="research-return" href="/research/">← All research</a>
          <header>
            {kind}
            <h1>{escape(title)}</h1>
            {citation}
            <p class="publication-credit">{escape(credit)}</p>
            {summary}{detail_links}
          </header>{detail_cover}
          <div class="research-article-body">{abstract_section}{article_sections(details[slug])}</div>
        </article>'''
        description = item["summary"] or f'{item["type"]} at {item["venue"]} ({item["year"]}). Authorship, overview, and source.'
        pages[route] = render_academic_document(
            template, name, route, title, description, detail_body, image=detail_image,
        )

    index_body = f'''<header class="research-mast">
      <div class="research-mast__row">
        <h1>Research</h1>
        <a class="research-scholar" href="{escape(scholar_url(profile))}" target="_blank" rel="noopener noreferrer">
          <img src="/assets/google-scholar.svg" alt="" width="17" height="17">
          Google Scholar <span aria-hidden="true">↗</span>
        </a>
      </div>
      <p class="research-deck">{escape(introduction)}</p>
    </header>
    <ul class="publication-list" role="list" aria-label="Publications and talks" data-widget-grid="publications">{"".join(cards)}</ul>'''
    pages["research"] = render_academic_document(template, name, "research", "Research", introduction, index_body)
    return pages


def render_section(profile, labels, language, section, details):
    page = page_path(language, section)
    title = labels[section + "_label"]
    heading = route_heading(title)
    rows = []
    for item in section_items(profile, section):
        href = page_link(page, language, f'{section}/{item["id"]}')
        if section == "projects":
            rows.append(project_record(item, href, "../" * len(page.parent.parts)))
        else:
            name, date, meta, summary, reference = entry_info(section, item, labels)
            rows.append(record(name, date, meta, summary, reference, href))
    list_class = "project-records" if section == "projects" else "records"
    content = f'<ul class="{list_class}">{"".join(rows)}</ul>'
    return title, f'<div class="section-page">{heading}{content}</div>'


def render_detail(item, labels, language, section, details):
    route = f'{section}/{item["id"]}'
    page = page_path(language, route)
    title, date, meta, lead, reference = entry_info(section, item, labels)
    back_url = escape(page_link(page, language, section))
    back = f'<a class="back-link" href="{back_url}">← {escape(labels[section + "_label"])}</a>'
    heading = route_heading(title, f"{date} · {meta}", reference=reference, back=back)
    figure = figure_for(item, "../" * len(page.parent.parts), labels["full_size_label"])
    body = f'<article class="detail-page">{heading}{figure}<div class="article-body">{article_sections(details[item["id"]])}</div></article>'
    return route, title, lead, body


def redirect(href):
    url = escape(href)
    return f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta http-equiv="refresh" content="0;url={url}">
<link rel="canonical" href="{PORTFOLIO_URL}{url}"><title>Redirecting</title></head>
<body><a href="{url}">Continue to the portfolio</a></body></html>
'''


def render_site(profile, copy):
    shell = Template((ROOT / "site/index.template.html").read_text(encoding="utf-8"))
    version = asset_version()
    language = "en"
    labels = ENGLISH_LABELS
    name = profile["name"]
    details = copy[language]
    pages = {
        SITE / page_path(language, route): document
        for route, document in render_reference_site(profile, details).items()
    }
    academic = Template((ROOT / "site/research.template.html").read_text(encoding="utf-8"))
    pages.update(
        (SITE / page_path(language, route), document)
        for route, document in render_research(academic, profile, details).items()
    )
    routes = []
    aliases = {"ko": "/"}
    for section in SECTIONS:
        if section == "research":
            continue
        if section in ("patents", "teaching"):
            records = render_academic_records(academic, profile, labels, details, section)
            pages.update((SITE / page_path(language, route), document) for route, document in records.items())
            continue
        if section == "education":
            pages[SITE / page_path(language, section)] = render_education(profile, labels, details)
            continue
        if section == "projects":
            aliases[section] = "/work/"
            for item in profile["projects"]:
                slug = item["id"]
                aliases[f"projects/{slug}"] = f"/work/{slug}/"
            continue
        title, body = render_section(profile, labels, language, section, details)
        routes.append((section, title, f"{name} · {title}", body))
        routes.extend(render_detail(item, labels, language, section, details)
                      for item in section_items(profile, section))
    for route, title, description, body in routes:
        pages[SITE / page_path(language, route)] = render_shell(
            shell, profile, labels, language, version, route, f"{title} | {name}",
            description or f"{name} · {title}", body,
        )
    pages[SITE / "sitemap.xml"] = sitemap(
        "" if path.parent == SITE else path.parent.relative_to(SITE).as_posix() for path in pages
    )
    pages[SITE / "robots.txt"] = f"User-agent: *\nAllow: /\nSitemap: {PORTFOLIO_URL}/sitemap.xml\n"
    pages.update((SITE / page_path(language, route), redirect(href)) for route, href in aliases.items())
    return pages


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--typst", help="Path to the Typst CLI, if it isn't on PATH.")
    parser.add_argument("--site-only", action="store_true", help="Build the site without recompiling the CV.")
    args = parser.parse_args()
    profile = json.loads((ROOT / "content/profile.json").read_text(encoding="utf-8"))
    details = json.loads((ROOT / "content/details.json").read_text(encoding="utf-8"))
    pages = render_site(profile, details)
    if not args.site_only:
        compiler = args.typst or shutil.which("typst")
        if compiler is None:
            parser.exit(1, "Typst CLI not found. Install it or pass --typst.\n")
        with TemporaryDirectory(dir=ROOT) as build_dir:
            output = Path(build_dir) / "cv.pdf"
            subprocess.run([compiler, "compile", "--root", str(ROOT), str(ROOT / "cv/cv.typ"), str(output)], check=True)
            (SITE / PDF).parent.mkdir(parents=True, exist_ok=True)
            output.replace(SITE / PDF)
        print(f"Built {SITE / PDF}")
    for path, page in pages.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(page, encoding="utf-8", newline="\n")
        print(f"Built {path}")


if __name__ == "__main__":
    main()
