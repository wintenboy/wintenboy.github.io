"""Write search and sharing metadata for the public portfolio."""

from html import escape
import json


SITE_URL = "https://wintenboy.com"
DEFAULT_IMAGE = (
    "/assets/portfolio-art/retro/research.webp",
    "Pixel-art time-series monitor and steel sample on a lab bench",
)
SECTION_NAMES = {"work": "Work", "research": "Research", "patents": "Patents", "teaching": "Teaching"}


def page_url(route=""):
    return SITE_URL + (f"/{route}/" if route else "/")


def profile_schema(profile):
    name = profile["name"]
    website = page_url() + "#website"
    person = page_url() + "#person"
    return [
        {"@type": "WebSite", "@id": website, "name": name, "url": page_url()},
        {"@type": "ProfilePage", "@id": page_url() + "#profile", "url": page_url(),
         "isPartOf": {"@id": website}, "mainEntity": {"@id": person}},
        {
            "@type": "Person",
            "@id": person,
            "name": name,
            "url": page_url(),
            "image": SITE_URL + "/assets/portrait.webp",
            "description": profile["bio"],
            "affiliation": {"@type": "CollegeOrUniversity", "name": profile["university"]},
            "sameAs": [link["href"] for link in profile["links"]],
        },
    ]


def page_head(name, route, title, description, *, image=DEFAULT_IMAGE, schema=None):
    url = page_url(route)
    picture, alt = image
    picture = SITE_URL + picture
    entries = [
        ("name", "description", description),
        ("name", "robots", "max-image-preview:large"),
        ("property", "og:type", "profile" if not route else "website"),
        ("property", "og:locale", "en_US"),
        ("property", "og:site_name", name),
        ("property", "og:title", title),
        ("property", "og:description", description),
        ("property", "og:url", url),
        ("property", "og:image", picture),
        ("property", "og:image:alt", alt),
        ("name", "twitter:card", "summary_large_image"),
        ("name", "twitter:title", title),
        ("name", "twitter:description", description),
        ("name", "twitter:image", picture),
        ("name", "twitter:image:alt", alt),
    ]
    lines = [f"<title>{escape(title)}</title>", f'<link rel="canonical" href="{escape(url)}">']
    lines.extend(f'<meta {kind}="{key}" content="{escape(value)}">' for kind, key, value in entries)
    section, separator, _ = route.partition("/")
    if separator and section in SECTION_NAMES:
        crumbs = [("Home", page_url()), (SECTION_NAMES[section], page_url(section)), (title.removesuffix(f" | {name}"), url)]
        schema = [*(schema or []), {
            "@type": "BreadcrumbList",
            "itemListElement": [
                {"@type": "ListItem", "position": position, "name": label, "item": href}
                for position, (label, href) in enumerate(crumbs, 1)
            ],
        }]
    if schema:
        data = json.dumps({"@context": "https://schema.org", "@graph": schema}, ensure_ascii=False)
        lines.append('<script type="application/ld+json">' + data.replace("<", "\\u003c") + "</script>")
    return "\n  ".join(lines)


def sitemap(routes):
    urls = "".join(f"  <url><loc>{escape(page_url(route))}</loc></url>\n" for route in sorted(routes))
    return '<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n' + urls + "</urlset>\n"
