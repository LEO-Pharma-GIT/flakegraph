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

_KEYS: dict[str, str] = {
    spelling.casefold(): names[0] for names in _COUNTRIES for spelling in names
}


def country_key(text: str) -> str | None:
    """The country a text names, as its two-letter ISO code; None when it names none."""

    return _KEYS.get(" ".join(text.split()).casefold())
