#let d = json("../content/profile.json")
#let catalog = json("../content/skills.json")
#let ink = rgb("#142942")
#let blue = rgb("#215479")
#let muted = rgb("#425671")
#let rule-color = rgb("#a9bad7")
#set document(title: d.name + " | Curriculum Vitae", author: d.name)
#set page(paper: "a4", margin: (x: 17mm, top: 14mm, bottom: 15mm), numbering: "1")
#set text(font: "New Computer Modern", size: 10.5pt, fill: ink)
#set par(leading: .48em, justify: false)
#show link: set text(fill: blue)
#let section(title) = block(above: 9pt, below: 5pt, width: 100%, sticky: true, stack(
  spacing: 4pt,
  text(size: 13pt, weight: "bold", fill: blue, title),
  line(length: 100%, stroke: .55pt + rule-color),
))
#let entry(item) = block(above: 7pt, below: 7pt, breakable: false, stack(
  spacing: 3pt,
  grid(columns: (1fr, auto), column-gutter: 10pt,
    text(weight: "bold", item.name), text(size: 9.5pt, fill: muted, item.period)),
  text(item.detail),
))
#let research-entry(item) = block(above: 9pt, below: 9pt, breakable: false)[
  #text(weight: "bold", item.title)
  #linebreak()
  #item.credit
  #linebreak()
  #emph(item.venue), #item.year. #item.details. #item.role.
  #if item.href != "" { [ #link(item.href)[#item.link_label]] }
]
#let patent(item) = block(above: 8pt, below: 8pt, breakable: false)[
  #text(weight: "bold", item.title)
  #linebreak()
  #item.inventors
  #linebreak()
  #item.status, #link(item.href)[#item.number]. #item.period.
]
#let course(item) = entry((
  name: item.name + " (" + item.code + ")",
  detail: item.role + ", " + item.institution,
  period: item.period,
))
#let mentorship(item) = entry((
  name: (item.name, item.at("role", default: none)).filter(part => part != none).join(" · "),
  detail: (item.detail, item.at("topic", default: none), item.at("outcome", default: none))
    .filter(part => part != none).join(" · "),
  period: item.period,
))
#let professional(item) = {
  let url = item.at("href", default: "")
  let name = if url != "" { link(url, item.name) } else { item.name }
  entry(item + (name: name,))
}
#let project(item) = block(above: 9pt, below: 9pt, breakable: false, stack(
  spacing: 3pt,
  grid(columns: (1fr, auto), column-gutter: 8pt,
    text(weight: "bold", item.name), text(size: 9.5pt, fill: muted, item.period)),
  [#text(fill: muted)[#item.organization · #item.role] #linebreak() #item.summary],
))
#let records(items, render) = items.map(render).join(v(3pt))
#let degree(item) = entry(item + (detail: [#item.detail #linebreak() #text(fill: muted)[GPA #item.gpa · Advisor #item.advisor]],))
#let credential(item) = grid(columns: (1fr, auto), column-gutter: 6pt,
  [#strong(item.name) · #item.detail#if "distinction" in item [ · #item.distinction]],
  text(size: 9.5pt, fill: muted, item.period))

#stack(
  spacing: 8pt,
  text(size: 36pt, weight: "bold", d.name),
  [#text(size: 12pt)[#d.role at #d.university] #linebreak() #text(fill: muted)[#d.lab]],
  d.links.map(item => link(item.href)[#item.label]).join([ · ]),
)

#section("Professional experience")
#records(d.professional_experience, professional)
#section("Education")
#records(d.education, degree)
#section("Research experience")
#records(d.experience, entry)
#section("Research interests")
#d.topics.join(" / ")
#section("Publications and presentations")
#records(d.research, research-entry)
#section("Patents")
#records(d.patents, patent)

#pagebreak()
#section("Projects")
#records(d.projects, project)
#section("Teaching")
#records(d.teaching, course)
#section("Mentoring")
#records(d.mentoring, mentorship)
#section("Honors")
#records(d.recognition, credential)
#section("Certifications")
#records(d.certifications, credential)
#section("Skills")
#catalog.skills.map(skill => skill.name).join(" · ")
