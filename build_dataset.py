"""
build_dataset.py - Build the parallel English/Turkish question set (data/questions.jsonl.gz).

Source: mledoze/countries (https://github.com/mledoze/countries), ODbL-1.0.
Turkish country names come from that dataset. Turkish spellings of capitals
(Moskova, Viyana, ...) were added by hand in TR_CAPITALS below.

Three question types, from easy to hard for a small model:
  continent  "On which continent is France located?"   / "Fransa hangi kıtada yer alır?"
  capital    "What is the capital of France?"           / "Fransa ülkesinin başkenti neresidir?"
  phone      "What is the international calling code of France?" / "... uluslararası telefon kodu nedir?"
The mix is deliberate: a 1.5B-3B model knows some of these and makes up the rest.

The output uses the MKQA line format, so collect.py can read it.
Usage:  python build_dataset.py countries.json data/questions.jsonl.gz
"""
import gzip
import json
import re
import sys
import unicodedata
from collections import Counter

TR_CAPITALS = {
    "Vienna": ["Viyana"], "Brussels": ["Brüksel"], "Sofia": ["Sofya"], "Sarajevo": ["Saraybosna"],
    "Copenhagen": ["Kopenhag"], "Algiers": ["Cezayir"], "Cairo": ["Kahire"], "Athens": ["Atina"],
    "Tbilisi": ["Tiflis"], "Rome": ["Roma"], "Lisbon": ["Lizbon"], "Warsaw": ["Varşova"],
    "Prague": ["Prag"], "Moscow": ["Moskova"], "Bucharest": ["Bükreş"], "Belgrade": ["Belgrad"],
    "Budapest": ["Budapeşte"], "Beijing": ["Pekin"], "Damascus": ["Şam"], "Tehran": ["Tahran"],
    "Baghdad": ["Bağdat"], "Riyadh": ["Riyad"], "Kabul": ["Kabil"], "Yerevan": ["Erivan"],
    "Baku": ["Bakü"], "Tashkent": ["Taşkent"], "Ashgabat": ["Aşkabat"], "Dushanbe": ["Duşanbe"],
    "Bishkek": ["Bişkek"], "Skopje": ["Üsküp"], "Tirana": ["Tiran"], "Chișinău": ["Kişinev"],
    "Ljubljana": ["Lübliyana"], "Nicosia": ["Lefkoşa"], "Muscat": ["Maskat"], "Sana'a": ["Sana"],
    "Beirut": ["Beyrut"], "Tripoli": ["Trablus"], "Khartoum": ["Hartum"], "Mogadishu": ["Mogadişu"],
    "Kuwait City": ["Kuveyt"], "Abu Dhabi": ["Abu Dabi"], "Islamabad": ["İslamabad"],
    "New Delhi": ["Yeni Delhi"], "Kathmandu": ["Katmandu"], "Dhaka": ["Dakka"],
    "Ulan Bator": ["Ulan Batur"], "Seoul": ["Seul"], "Jakarta": ["Cakarta"],
    "Mexico City": ["Meksiko"], "Washington D.C.": ["Vaşington"], "Ottawa": ["Ottava"],
    "Canberra": ["Kanberra"], "Tunis": ["Tunus"], "London": ["Londra"], "Podgorica": ["Podgoritsa"],
    "Bogotá": ["Bogota"], "Phnom Penh": ["Phnom Penh", "Pnom Pen"], "Kyiv": ["Kiev"],
}

# Answers that are common and defensible besides the official capital
EXTRA_CAPITALS = {
    "BO": ["La Paz"], "MY": ["Putrajaya"], "LK": ["Sri Jayawardenepura Kotte", "Kotte"],
    "BJ": ["Cotonou"], "SZ": ["Mbabane"], "KI": ["Tarawa"], "MM": ["Nay Pyi Taw", "Naypyitaw"],
    "CH": ["Berne"], "GQ": ["Malabo"], "ID": ["Nusantara"], "KZ": ["Nur-Sultan"],
    "US": ["Washington", "Washington, D.C."], "MN": ["Ulaanbaatar"], "YE": ["Sanaa"],
    "TD": ["Ndjamena"], "TO": ["Nukualofa"], "UA": ["Kiev"], "GD": ["Saint George's"],
    "AG": ["St. John's"],
}

CONTINENT = {
    "Europe": ["Europe", "Avrupa"], "Asia": ["Asia", "Asya"], "Africa": ["Africa", "Afrika"],
    "Oceania": ["Oceania", "Okyanusya"],
    "South America": ["South America", "Güney Amerika"],
    "North America": ["North America", "Kuzey Amerika"],
    "Central America": ["North America", "Kuzey Amerika", "Central America", "Orta Amerika"],
    "Caribbean": ["North America", "Kuzey Amerika", "Caribbean", "Karayipler"],
}
# Countries that span two continents: both answers count as correct
TRANSCONTINENTAL = {"RU": ["Europe", "Asia"], "TR": ["Europe", "Asia"], "KZ": ["Europe", "Asia"],
                    "AZ": ["Europe", "Asia"], "GE": ["Europe", "Asia"], "AM": ["Europe", "Asia"],
                    "CY": ["Europe", "Asia"], "EG": ["Africa", "Asia"]}

EXCLUDE = {"IL", "VA"}  # politically contested in this setting / not a UN member
NEEDS_THE = {"US", "GB", "NL", "PH", "BS", "MV", "AE", "CF", "CD", "DO", "MH", "SB", "KM", "SC", "GM"}
TR_NAME_FIX = {"WS": "Samoa"}


def tr_capitalize(s):
    first = {"i": "İ", "ı": "I"}.get(s[0], s[0].upper())
    return first + s[1:]


def norm(s):  # same logic as collect.normalize (used to check whether the answer is in the question)
    s = s.replace("I", "ı").replace("İ", "i").lower()
    s = s.translate(str.maketrans({"ı": "i", "ş": "s", "ğ": "g", "ç": "c", "ö": "o", "ü": "u"}))
    s = "".join(ch for ch in unicodedata.normalize("NFKD", s) if not unicodedata.combining(ch))
    s = re.sub(r"[’'`´]", " ", s)
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def contains(text, gold):
    return re.search(r"(?<!\w)" + re.escape(norm(gold)) + r"(?!\w)", norm(text)) is not None


def item(qid, qtype, en_q, tr_q, golds_en, golds_tr):
    return {"example_id": qid, "qtype": qtype,
            "queries": {"en": en_q, "tr": tr_q},
            "answers": {"en": [{"type": "entity", "text": golds_en[0], "aliases": golds_en[1:]}],
                        "tr": [{"type": "entity", "text": golds_tr[0], "aliases": golds_tr[1:]}]}}


def main(src, out):
    data = json.load(open(src, encoding="utf-8"))
    items, dropped = [], []
    for c in data:
        code = c["cca2"]
        if not c.get("unMember") or code in EXCLUDE:
            continue
        en = c["name"]["common"]
        en = ("the " + en) if code in NEEDS_THE else en
        tr = tr_capitalize(TR_NAME_FIX.get(code, c["translations"]["tur"]["common"]))

        # capital
        caps = list(c["capital"]) + EXTRA_CAPITALS.get(code, [])
        caps_tr = [t for cap in caps for t in TR_CAPITALS.get(cap, [])]
        golds = caps + caps_tr
        items.append(item(f"{code}-capital", "capital",
                          f"What is the capital of {en}?", f"{tr} ülkesinin başkenti neresidir?",
                          golds, caps_tr + caps if caps_tr else golds))

        # continent (Australia excluded: the natural answer to "which continent is Australia on"
        # is "Australia", which the continent scheme here does not use)
        sub = c.get("subregion", "")
        key = sub if c["region"] == "Americas" else c["region"]
        if key not in CONTINENT:
            key = "North America" if c["region"] == "Americas" else key
        golds = list(CONTINENT[key])
        for extra in TRANSCONTINENTAL.get(code, []):
            golds += [g for g in CONTINENT[extra] if g not in golds]
        if code != "AU":
            items.append(item(f"{code}-continent", "continent",
                              f"On which continent is {en} located?", f"{tr} hangi kıtada yer alır?",
                              golds, golds[1::2] + golds[0::2]))

        # calling code (small island states in the +1 zone are excluded: their codes look like +1-xxx)
        root, suf = c["idd"]["root"], c["idd"]["suffixes"]
        if not (root == "+1" and code not in ("US", "CA")):
            cc = root + suf[0] if len(suf) == 1 else root
            items.append(item(f"{code}-phone", "phone",
                              f"What is the international calling code of {en}?",
                              f"{tr} ülkesinin uluslararası telefon kodu nedir?", [cc], [cc]))

    # Drop questions whose answer appears in the question (e.g. "capital of Luxembourg" -> Luxembourg)
    clean = []
    for it in items:
        golds = [a["text"] for l in ("en", "tr") for a in it["answers"][l]] + \
                [x for l in ("en", "tr") for a in it["answers"][l] for x in a["aliases"]]
        if any(contains(it["queries"][l], g) for l in ("en", "tr") for g in golds):
            dropped.append(it["example_id"])
        else:
            clean.append(it)

    with gzip.open(out, "wt", encoding="utf-8") as f:
        for it in clean:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(f"{len(clean)} questions written: {dict(Counter(i['qtype'] for i in clean))}")
    print(f"{len(dropped)} questions dropped because the answer appears in the question: {', '.join(dropped)}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
