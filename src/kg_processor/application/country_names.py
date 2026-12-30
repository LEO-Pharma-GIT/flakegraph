# SPDX-License-Identifier: Apache-2.0
"""The names and codes a country is written with in data files.

A column of countries often writes one country two ways - "DE" beside
"Germany", "USA" beside "US" - and counting by country then splits one
country in two. This maps each such spelling to one key, so the spellings of
one country can be told apart from different countries. It covers the
countries business and research data name most often: the two- and
three-letter ISO 3166 codes, the English name, the common short forms and the native
name where it differs.
"""

from __future__ import annotations

import re

# (two-letter code, three-letter code, English name, other spellings...)
_COUNTRIES: tuple[tuple[str, ...], ...] = (
    ("AR", "ARG", "Argentina"),
    ("AT", "AUT", "Austria", "Österreich", "Oesterreich"),
    ("AU", "AUS", "Australia"),
    ("BE", "BEL", "Belgium", "Belgique", "België"),
    ("BG", "BGR", "Bulgaria"),
    ("BR", "BRA", "Brazil", "Brasil"),
    ("CA", "CAN", "Canada"),
    ("CH", "CHE", "Switzerland", "Schweiz", "Suisse", "Svizzera"),
    ("CL", "CHL", "Chile"),
    ("CN", "CHN", "China", "PRC"),
    ("CO", "COL", "Colombia"),
    ("CY", "CYP", "Cyprus"),
    ("CZ", "CZE", "Czech Republic", "Czechia"),
    ("DE", "DEU", "Germany", "Deutschland", "GER"),
    ("DK", "DNK", "Denmark", "Danmark"),
    ("EE", "EST", "Estonia"),
    ("EG", "EGY", "Egypt"),
    ("ES", "ESP", "Spain", "España", "Espana"),
    ("FI", "FIN", "Finland", "Suomi"),
    ("FR", "FRA", "France"),
    ("GB", "GBR", "United Kingdom", "UK", "U.K.", "Great Britain", "Britain"),
    ("GR", "GRC", "Greece", "Hellas"),
    ("HK", "HKG", "Hong Kong"),
    ("HR", "HRV", "Croatia"),
    ("HU", "HUN", "Hungary"),
    ("ID", "IDN", "Indonesia"),
    ("IE", "IRL", "Ireland"),
    ("IL", "ISR", "Israel"),
    ("IN", "IND", "India"),
    ("IS", "ISL", "Iceland"),
    ("IT", "ITA", "Italy", "Italia"),
    ("JP", "JPN", "Japan"),
    ("KR", "KOR", "South Korea", "Korea", "Republic of Korea"),
    ("KW", "KWT", "Kuwait"),
    ("LT", "LTU", "Lithuania"),
    ("LU", "LUX", "Luxembourg"),
    ("LV", "LVA", "Latvia"),
    ("MT", "MLT", "Malta"),
    ("MX", "MEX", "Mexico", "México"),
    ("MY", "MYS", "Malaysia"),
    ("NL", "NLD", "Netherlands", "The Netherlands", "Holland", "Nederland"),
    ("NO", "NOR", "Norway", "Norge"),
    ("NZ", "NZL", "New Zealand"),
    ("PH", "PHL", "Philippines"),
    ("PL", "POL", "Poland", "Polska"),
    ("PT", "PRT", "Portugal"),
    ("QA", "QAT", "Qatar"),
    ("RO", "ROU", "Romania"),
    ("RS", "SRB", "Serbia"),
    ("RU", "RUS", "Russia", "Russian Federation"),
    ("SA", "SAU", "Saudi Arabia", "KSA"),
    ("SE", "SWE", "Sweden", "Sverige"),
    ("SG", "SGP", "Singapore"),
    ("SI", "SVN", "Slovenia"),
    ("SK", "SVK", "Slovakia"),
    ("TH", "THA", "Thailand"),
    ("TR", "TUR", "Turkey", "Türkiye", "Turkiye"),
    ("TW", "TWN", "Taiwan"),
    ("AE", "ARE", "United Arab Emirates", "UAE", "U.A.E."),
    ("US", "USA", "United States", "United States of America", "U.S.", "U.S.A.", "America"),
    ("VN", "VNM", "Vietnam", "Viet Nam"),
    ("ZA", "ZAF", "South Africa"),
)

# What a country's people and things are called, which names it as well.
_ADJECTIVES = {
    "AE": "Emirati",
    "AR": "Argentinian",
    "AT": "Austrian",
    "AU": "Australian",
    "BE": "Belgian",
    "BG": "Bulgarian",
    "BR": "Brazilian",
    "CA": "Canadian",
    "CH": "Swiss",
    "CL": "Chilean",
    "CN": "Chinese",
    "CO": "Colombian",
    "CY": "Cypriot",
    "CZ": "Czech",
    "DE": "German",
    "DK": "Danish",
    "EE": "Estonian",
    "EG": "Egyptian",
    "ES": "Spanish",
    "FI": "Finnish",
    "FR": "French",
    "GB": "British",
    "GR": "Greek",
    "HR": "Croatian",
    "HU": "Hungarian",
    "ID": "Indonesian",
    "IE": "Irish",
    "IL": "Israeli",
    "IN": "Indian",
    "IS": "Icelandic",
    "IT": "Italian",
    "JP": "Japanese",
    "KR": "Korean",
    "KW": "Kuwaiti",
    "LT": "Lithuanian",
    "LV": "Latvian",
    "MT": "Maltese",
    "MX": "Mexican",
    "MY": "Malaysian",
    "NL": "Dutch",
    "NO": "Norwegian",
    "PL": "Polish",
    "PT": "Portuguese",
    "QA": "Qatari",
    "RO": "Romanian",
    "RS": "Serbian",
    "RU": "Russian",
    "SA": "Saudi",
    "SE": "Swedish",
    "SI": "Slovenian",
    "SK": "Slovak",
    "TH": "Thai",
    "TR": "Turkish",
    "TW": "Taiwanese",
    "US": "American",
    "VN": "Vietnamese",
    "ZA": "South African",
}
# A spelling this short is an abbreviation, which other words share.
_LONGEST_ABBREVIATION = 4

_KEYS: dict[str, str] = {
    spelling.casefold(): names[0] for names in _COUNTRIES for spelling in names
}


def country_key(text: str) -> str | None:
    """The country a text names, as its two-letter ISO code; None when it names none."""

    return _KEYS.get(" ".join(text.split()).casefold())


def countries_named(text: str) -> dict[str, list[str]]:
    """The countries a text names in words: each one's code, with the spellings used.

    Abbreviations are left out, since "US" or "IN" may be another word.
    """

    named: dict[str, list[str]] = {}
    for names in _COUNTRIES:
        found = [
            name
            for name in names[2:]
            if (name == names[2] or len(name) > _LONGEST_ABBREVIATION) and _stands_in(name, text)
        ]
        if found:
            named[names[0]] = found
    return named


def mentions_country(text: str, code: str) -> bool:
    """Whether a text mentions a country in any way: a name, its code or its adjective."""

    names = next(names for names in _COUNTRIES if names[0] == code)
    adjective = _ADJECTIVES.get(code)
    if adjective and _stands_in(adjective, text, re.IGNORECASE):
        return True
    return any(
        # File names set a code off with underscores and digits: "harvest_FR2".
        re.search(rf"(?<![A-Za-z]){re.escape(name)}(?![A-Za-z])", text) is not None
        if len(name) <= _LONGEST_ABBREVIATION
        else _stands_in(name, text, re.IGNORECASE)
        for name in names
    )


def _stands_in(name: str, text: str, flags: int = 0) -> bool:
    return re.search(rf"(?<!\w){re.escape(name)}(?!\w)", text, flags) is not None
