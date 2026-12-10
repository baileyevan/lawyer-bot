"""Milestone 3 AC5, AC8: the Opinion selection TOML."""

import pytest

from lawyer_bot.ingest.errors import InputError
from lawyer_bot.ingest.opinion_config import load_selection, parse_selection

BASE = """
[[court]]
id = "ga"
jurisdiction = "GA"
level = "state_supreme"

[[keyword]]
phrase = "security deposit"
practice_area = "landlord_tenant"
"""


def test_packaged_courts():
    config = load_selection()
    expected = {
        "ga": ("GA", "state_supreme", ("GA",)),
        "gactapp": ("GA", "state_appellate", ("GA",)),
        "ca11": ("federal", "federal_appellate", ("GA",)),
        "cal": ("CA", "state_supreme", ("CA",)),
        "calctapp": ("CA", "state_appellate", ("CA",)),
        "ca9": ("federal", "federal_appellate", ("CA",)),
        "tex": ("TX", "state_supreme", ("TX",)),
        "texapp": ("TX", "state_appellate", ("TX",)),
        "ca5": ("federal", "federal_appellate", ("TX",)),
    }
    expected |= {f"txctapp{n}": ("TX", "state_appellate", ("TX",)) for n in range(1, 16)}
    actual = {c.id: (c.jurisdiction, c.level, c.covered_states) for c in config.courts.values()}
    assert actual == expected
    assert "texcrimapp" not in config.courts


def test_packaged_limits_and_patterns():
    config = load_selection()
    assert (config.per_statute_limit, config.per_keyword_limit, config.min_mentions) == (20, 25, 2)
    assert config.max_piece_chars == 3000
    for name in (
        "State v. Doe",
        "The State v. Doe",
        "Doe v. State",
        "Doe v. The State of Georgia",
        "People v. Roe",
        "United States v. Roe",
    ):
        assert config.is_criminal(name), name
    for name in ("Doe v. Statewide Insurance Co.", "Roe v. Peoples Bank", "Doe v. Roe"):
        assert not config.is_criminal(name), name


def test_packaged_keywords_cover_every_practice_area():
    config = load_selection()
    phrases = {k.phrase: k for k in config.keywords}
    required = [
        "negligence",
        "comparative negligence",
        "comparative fault",
        "proximate cause",
        "wrongful death",
        "premises liability",
        "security deposit",
        "dispossessory",
        "unlawful detainer",
        "forcible detainer",
        "warranty of habitability",
        "eviction",
        "Fair Debt Collection Practices Act",
        "debt collector",
        "repossession",
        "deficiency judgment",
        "Fair Business Practices Act",
        "Deceptive Trade Practices",
        "Consumers Legal Remedies Act",
        "Fair Credit Reporting Act",
        "wrongful termination",
        "wrongful discharge",
        "at-will employment",
        "Fair Labor Standards Act",
        "overtime",
        "Title VII",
        "hostile work environment",
        "Americans with Disabilities Act",
        "Age Discrimination in Employment Act",
    ]
    assert set(required) <= set(phrases)
    assert {k.practice_area for k in config.keywords} == {
        "personal_injury",
        "landlord_tenant",
        "debt_consumer",
        "employment",
    }
    assert phrases["dispossessory"].states == ("GA",)
    assert phrases["unlawful detainer"].states == ("CA",)
    assert phrases["forcible detainer"].states == ("TX",)
    assert phrases["negligence"].states == ("GA", "CA", "TX")


def test_keyword_matching_is_whole_word_and_case_insensitive():
    config = load_selection()
    k = {k.phrase: k for k in config.keywords}
    assert (
        k["comparative negligence"].count("Comparative\nNegligence and comparative negligence") == 2
    )
    assert k["negligence"].count("negligences, nonnegligence") == 0
    assert k["at-will employment"].count("an At-Will Employment rule") == 1


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (
            '[[keyword]]\nphrase = "x"\npractice_area = "criminal"',
            r"keyword 'x': unknown Practice Area 'criminal'",
        ),
        (
            '[[keyword]]\nphrase = "  "\npractice_area = "employment"',
            "keyword entry 2: phrase is empty",
        ),
        (
            '[[keyword]]\nphrase = "x"\npractice_area = "employment"\nstates = ["NY"]',
            "keyword 'x': states",
        ),
        (
            '[[court]]\nid = "nysupct"\njurisdiction = "NY"\nlevel = "state_supreme"',
            "court nysupct: unknown Jurisdiction 'NY'",
        ),
        (
            '[[court]]\nid = "ca2"\njurisdiction = "federal"\nlevel = "federal_appellate"',
            "court ca2: states",
        ),
        ('[[court]]\nid = "x"\njurisdiction = "GA"\nlevel = "trial"', "court x: level"),
        (
            '[[court]]\nid = "ga"\njurisdiction = "GA"\nlevel = "state_supreme"',
            "court ga is listed twice",
        ),
        ("[limits]\nmin_mentions = 0", "min_mentions must be a positive"),
        ('criminal_case_name_patterns = ["("]', "is invalid"),
    ],
)
def test_validation_names_the_entry(extra, message):
    text = (
        BASE + "\n" + extra
        if not extra.startswith(("[limits]", "criminal"))
        else extra + "\n" + BASE
    )
    with pytest.raises(InputError, match=message):
        parse_selection(text)


def test_needs_courts_and_keywords():
    with pytest.raises(InputError, match="no \\[\\[keyword\\]\\]"):
        parse_selection(BASE.split("[[keyword]]")[0])
    with pytest.raises(InputError, match="not valid TOML"):
        parse_selection("[[court")


def test_criminal_patterns_ignore_case():
    config = load_selection()
    for name in (
        "STATE v. DOE",
        "the state v. doe",
        "Doe v. STATE OF GEORGIA",
        "PEOPLE V. ROE",
        "UNITED STATES v. ROE",
    ):
        assert config.is_criminal(name), name
    assert not config.is_criminal("DOE v. STATEWIDE INSURANCE CO.")
