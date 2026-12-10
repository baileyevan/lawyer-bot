"""A small synthetic CourtListener snapshot that exercises every selection rule.

Every case name, docket number, citation and sentence is made up.
"""

from fixtures.courtlistener import (
    cluster_row,
    court_rows,
    html_opinion,
    inline_pre,
    sentences,
)

STATUTE = "O.C.G.A. § 44-7-34"


def body(topic: str, extra: str = "") -> str:
    return html_opinion([sentences(topic, 8), extra, sentences(topic, 8, 8)])


# cluster id: (court, case name, citation_count, date_filed, extra paragraph)
CLUSTERS = {
    101: (
        "ga",
        "Alpha Realty v. Bower",
        50,
        "2016-02-01",
        "Under O.C.G.A. § 44-7-34 a security deposit comes back; the security deposit did.",
    ),
    102: ("gactapp", "Cedar Homes v. Dunn", 5, "2005-03-01", "See OCGA § 44-7-34 (a)."),
    103: ("gactapp", "Elm Leasing v. Ford", 5, "1999-03-01", "See OCGA § 44-7-34."),
    104: (
        "cal",
        "Lee v. Amber Cab Co.",
        5000,
        "1975-04-21",
        "We adopt comparative negligence. Comparative negligence replaces the old bar. "
        "Pure comparative negligence applies.",
    ),
    105: ("ga", "State v. Doe", 900, "2001-01-01", "See OCGA § 44-7-34."),
    106: ("ga", "Grove v. Hill", 900, "2001-01-01", "See OCGA § 44-7-34."),
    107: ("ga", "Ivy v. Jade", 900, "2001-01-01", "See OCGA § 44-7-34."),
    108: (
        "texcrimapp",
        "Kale v. Lime",
        900,
        "2001-01-01",
        "comparative negligence, comparative negligence",
    ),
    109: ("gactapp", "Moss v. Nash", 900, "2001-01-01", "See OCGA § 44-7-34."),
    110: ("gactapp", "Oak v. Pine", 900, "2001-01-01", "See OCGA § 44-7-34."),
    111: ("ga", "Quill v. Reed", 900, "2001-01-01", "Nothing relevant here."),
    112: (
        "ca11",
        "Sage v. Thyme Corp.",
        30,
        "2012-06-01",
        "A debt collector called. The debt collector lied.",
    ),
    113: ("gactapp", "Umber v. Vale", 900, "2001-01-01", "Ordinary negligence once."),
    114: ("ga", "Willow v. Xeno", 40, "2010-07-01", "OCGA § 44-7-34 governs."),
    116: (
        "cal",
        "Aster v. Birch",
        100,
        "1980-01-01",
        "comparative negligence and comparative negligence",
    ),
    117: (
        "gactapp",
        "Yarrow v. Zinnia",
        2,
        "2003-01-01",
        "A dispossessory warrant; the dispossessory court.",
    ),
}
DOCKET_NUMBERS = {102: "A05A0001", 117: ""}


def scenario() -> dict[str, list[dict]]:
    dockets, clusters, opinions = [], [], []
    for cid, (court, name, cites, day, extra) in CLUSTERS.items():
        dockets.append(
            {
                "id": 1000 + cid,
                "court_id": court,
                "docket_number": DOCKET_NUMBERS.get(cid, f"S{cid}"),
                "case_name": name,
            }
        )
        kw = {}
        if cid == 106:
            kw["precedential_status"] = "Unpublished"
        if cid == 107:
            kw["blocked"] = "t"
        clusters.append(cluster_row(cid, 1000 + cid, name, day, cites, **kw))
        text = body(f"case{cid}", extra)
        if cid == 110:
            text = "<p>See OCGA § 44-7-34. Short.</p>"
        row = {
            "id": 5000 + cid,
            "cluster_id": cid,
            "type": "010combined",
            "html_with_citations": text,
        }
        if cid == 104:
            row = {
                "id": 5104,
                "cluster_id": cid,
                "type": "020lead",
                "html_lawbox": text,
                "plain_text": "PLAIN TEXT MUST NOT BE USED",
            }
            opinions.append(
                {
                    "id": 6104,
                    "cluster_id": cid,
                    "type": "030concurrence",
                    "html": body("concurrence", "CONCURRENCE TEXT comparative negligence"),
                }
            )
        if cid == 109:
            row["type"] = "040dissent"
        if cid == 114:
            # CourtListener's plain-text structure: <pre class="inline"> around citations.
            row["html_with_citations"] = inline_pre(
                sentences("case114", 8) + "\n\nOCGA § 44-7-34 governs. We overrule Cedar "
                "Homes v. Dunn, ",
                (102, "S102"),
                ".\n\n" + sentences("case114", 8, 8),
            )
        opinions.append(row)
    opinions.append(
        {
            "id": 6101,
            "cluster_id": 101,
            "type": "040dissent",
            "html_with_citations": body("dissent", "DISSENT TEXT security deposit"),
        }
    )
    citations = [
        {"id": 1, "volume": "2016", "reporter": "WL", "page": "123", "type": 7, "cluster_id": 101},
        {
            "id": 2,
            "volume": "800",
            "reporter": "S.E.2d",
            "page": "10",
            "type": 3,
            "cluster_id": 101,
        },
        {"id": 3, "volume": "300", "reporter": "Ga.", "page": "1", "type": 2, "cluster_id": 101},
        {
            "id": 4,
            "volume": "99",
            "reporter": "Cal. 3d",
            "page": "501",
            "type": 2,
            "cluster_id": 104,
        },
        {"id": 5, "volume": "999", "reporter": "P.2d", "page": "1", "type": 3, "cluster_id": 104},
        {
            "id": 6,
            "volume": "99",
            "reporter": "Cal. 3d",
            "page": "501",
            "type": 2,
            "cluster_id": 116,
        },
        {"id": 7, "volume": "900", "reporter": "F.3d", "page": "1", "type": 1, "cluster_id": 112},
        {"id": 8, "volume": "2010", "reporter": "WL", "page": "555", "type": 7, "cluster_id": 114},
        {
            "id": 9,
            "volume": "400",
            "reporter": "Ga. App.",
            "page": "9",
            "type": 2,
            "cluster_id": 103,
        },
    ]
    return {
        "courts": court_rows(),
        "dockets": dockets,
        "opinion-clusters": clusters,
        "citations": citations,
        "opinions": opinions,
    }
