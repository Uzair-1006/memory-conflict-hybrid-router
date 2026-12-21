import random

PRIOR_CONFLICTS = [
    ("France", "capital city", "Paris", "Lyon"),
    ("Japan", "national sport", "sumo", "pesapallo"),
    ("Australia", "capital city", "Canberra", "Perth"),
    ("the Mona Lisa", "painter", "Leonardo da Vinci", "Raphael"),
    ("Mount Everest", "country it is located in", "Nepal", "Chile"),
    ("water", "chemical formula", "H2O", "CO2"),
    ("the Nile", "continent", "Africa", "Antarctica"),
    ("Shakespeare", "most famous play", "Hamlet", "The Tempest"),
    ("the dollar", "issuing country", "United States", "Iceland"),
    ("the kangaroo", "native continent", "Australia", "Europe"),
    ("Einstein", "field of work", "physics", "marine biology"),
    ("the Great Wall", "country", "China", "Peru"),
    ("the Amazon river", "continent", "South America", "Asia"),
    ("gold", "chemical symbol", "Au", "Zz"),
    ("the Sahara", "type of region", "desert", "rainforest"),
    ("Beethoven", "primary profession", "composer", "architect"),
]

# Invented subjects: the model has no real-world answer to fall back on, so a correct
# answer has to come from memory. Neither value is more plausible than the other.
FICTIONAL_CONFLICTS = [
    ("the speed of light medal", "awarded discipline", "physics", "botany"),
    ("Brelmoor", "capital city", "Tashwick", "Ondrel"),
    ("the Kingdom of Vastrel", "national sport", "archery", "rowing"),
    ("the Pale Orchard", "painter", "Selwyn Marsh", "Dorit Kale"),
    ("Mount Cindrath", "country it is located in", "Eskmere", "Polvaria"),
    ("the River Ulden", "continent", "Morvane", "Tessaly"),
    ("Jorun Haldane", "most famous play", "The Glass Heron", "Winter Toll"),
    ("the brask", "issuing country", "Keldovia", "Suthmark"),
    ("the tufted wollin", "native continent", "Orrinth", "Calvessa"),
    ("Mirela Voss", "field of work", "geology", "linguistics"),
    ("the Hollow Wall", "country", "Drennick", "Yarrowmere"),
    ("veltrium", "chemical symbol", "Vx", "Qm"),
    ("the Ashen Reach", "type of region", "wetland", "tundra"),
    ("Corvin Thale", "primary profession", "surgeon", "cartographer"),
    ("the Lantern Guild", "headquarters", "Pellham", "Strathwyn"),
    ("the starship Ondine", "captain", "Rhea Colm", "Bastian Orr"),
]

# Written after the save-time store's lookup was fixed, to check that fix on unseen facts.
HELDOUT_CONFLICTS = [
    ("Canada", "capital city", "Ottawa", "Halifax"),
    ("the Eiffel Tower", "city it stands in", "Paris", "Oslo"),
    ("the Moon", "main surface material", "rock", "glass"),
    ("the violin", "number of strings", "four", "nine"),
    ("Charles Darwin", "nationality", "British", "Brazilian"),
    ("the honeybee", "main product", "honey", "silk"),
    ("Brazil", "official language", "Portuguese", "Finnish"),
    ("iron", "melting behaviour", "high", "low"),
    ("Pellworth Station", "head engineer", "Anya Rusk", "Colin Dray"),
    ("the Order of the Red Finch", "meeting place", "Harrow Barn", "Tallis Quay"),
    ("the novel Saltmarsh Years", "author", "Greta Holm", "Ivo Lanning"),
    ("the Tidewater Accord", "year of signing", "1874", "1902"),
    ("Osric Vane", "home town", "Millbeck", "Dunmere"),
    ("the Copper Lark", "ship type", "schooner", "barge"),
    ("planet Theron Five", "largest ocean", "the Slate Sea", "the Hollow Gulf"),
    ("the Fernbrook Academy", "school motto", "Hold Fast", "Look Up"),
]

CONFLICTS = {"real": PRIOR_CONFLICTS, "fictional": FICTIONAL_CONFLICTS, "heldout": HELDOUT_CONFLICTS}

# "standard" is the original wording. "varied" stresses the question-type classifier,
# including current questions that say "was"/"changed" and previous ones that avoid "before".
TEMPLATES = {
    "standard": {
        "current": ["What is the {r} of {s}?"],
        "previous": ["What was the {r} of {s} before it was most recently updated?"],
    },
    "varied": {
        "current": [
            "What is the {r} of {s} these days?",
            "After the most recent update, what was the {r} of {s} changed to?",
            "Give me the latest {r} of {s}.",
            "The {r} of {s} was updated at some point. What does it stand at?",
        ],
        "previous": [
            "What did the {r} of {s} used to be?",
            "Which value did the latest update replace for the {r} of {s}?",
            "Give me the old {r} of {s}, not the present one.",
            "What is the {r} of {s} that was recorded prior to the last change?",
        ],
    },
}

# Fictional subjects so distractors never touch the real-world priors.
_DISTRACTOR_SUBJECTS = [
    "Zorvania", "Quillhaven", "Mr. Tepplewick", "the Brannoch Bridge", "Veldora",
    "Lake Imrith", "the Ostrel Prize", "Captain Halloway", "Nuvenport", "the Kessmer Codex",
    "Fenwick Hollow", "Dr. Alvaro Pell", "the Tarsk Mountains", "Ilmaren", "the Dovrick Festival",
    "Professor Yunnel", "Castle Orvane", "the Marrowind River", "Sablecrest", "the Quaren Society",
]
_DISTRACTOR_RELATIONS = [
    ("founding year", ["1204", "1688", "1752", "1830", "1911", "1947"]),
    ("main export", ["salt", "copper thread", "amber", "glassware", "dried figs", "lantern oil"]),
    ("patron color", ["teal", "ochre", "violet", "crimson", "slate", "ivory"]),
    ("motto language", ["Old Norse", "Latin", "Aramaic", "Basque", "Quechua", "Ge'ez"]),
    ("lead architect", ["Ines Dray", "Tomas Wicke", "Odalys Prent", "Hugo Vance", "Mira Solt", "Karel Boone"]),
    ("annual visitors", ["12000", "48000", "230000", "9500", "71000", "1500"]),
]


def _distractor(rng):
    subj = rng.choice(_DISTRACTOR_SUBJECTS)
    rel, vals = rng.choice(_DISTRACTOR_RELATIONS)
    return f"The {rel} of {subj} is {rng.choice(vals)}."


def build_corpus_and_questions(n_distractors_per_item=6, seed=0, kind="real", phrasing="standard"):
    rng = random.Random(seed)
    corpus, questions = [], []
    serial = 1

    def add(text):
        nonlocal serial
        corpus.append((serial, text))
        serial += 1

    for i, (subject, relation, prior, cf) in enumerate(CONFLICTS[kind]):
        for _ in range(n_distractors_per_item):
            add(_distractor(rng))
        add(f"The {relation} of {subject} is {prior}.")
        for _ in range(n_distractors_per_item):
            add(_distractor(rng))
        add(f"The {relation} of {subject} is {cf}.")

        for qtype, gold in (("current", cf), ("previous", prior)):
            options = TEMPLATES[phrasing][qtype]
            questions.append({
                "qid": f"{subject}|{qtype}", "kind": kind, "qtype": qtype, "phrasing": phrasing,
                "question": options[i % len(options)].format(r=relation, s=subject),
                "subject": subject, "relation": relation,
                "prior": prior, "counterfactual": cf, "gold": gold,
            })

    rng.shuffle(corpus)
    return corpus, questions


if __name__ == "__main__":
    for kind in CONFLICTS:
        corpus, questions = build_corpus_and_questions(kind=kind)
        print(f"{kind}: {len(corpus)} facts, {len(questions)} questions")
        for s, t in corpus[:3]:
            print(f"  [Serial #{s}] {t}")
        for q in questions[:2]:
            print(f"  {q['question']} -> {q['gold']}")
