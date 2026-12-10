import json
import random
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Question:
    text: str
    options: tuple[str, str, str]
    answer: int
    explanation: str
    subject: str = ""


BASE_DIR = Path(__file__).resolve().parent

CATEGORY_LABELS = {
    "vocab": "📖 Lug'at",
    "grammar": "📐 Grammatika",
}

LEVEL_LABELS = {
    "A1.1": "A1.1 - Boshlang'ich (1-qism)",
    "A1.2": "A1.2 - Boshlang'ich (2-qism)",
    "A2.1": "A2.1 - Elementar (1-qism)",
    "A2.2": "A2.2 - Elementar (2-qism)",
    "B1": "B1 - O'rta daraja",
    "B2": "B2 - Yuqori o'rta daraja",
    "C1": "C1 - Ilg'or daraja",
    "C2": "C2 - Mukammal daraja",
}

_ARTICLES = ("der", "die", "das")
_KELISHIK_CHOICES = (
    "Akkusativ",
    "Dativ",
    "Genitiv",
    "Akkusativ / Dativ",
)
_PREPOSITION_POOL = (
    "auf",
    "über",
    "an",
    "mit",
    "für",
    "um",
    "bei",
    "vor",
    "von",
    "aus",
    "zu",
    "nach",
    "in",
)


def _truncate(value: str, limit: int) -> str:
    value = " ".join(value.split()).strip()
    if len(value) <= limit:
        return value
    return value[: limit - 1].rstrip() + "…"


def _load_json(filename: str) -> dict:
    path = BASE_DIR / filename
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _split_half(items: list, part: int) -> list:
    midpoint = (len(items) + 1) // 2
    return items[:midpoint] if part == 1 else items[midpoint:]


def _meaning_tokens(value: str) -> set[str]:
    return {
        part.strip().casefold()
        for part in re.split(r"[,;/]", value)
        if len(part.strip()) >= 3
    }


def _normalize_term(value: str) -> str:
    cleaned = re.sub(r"\s*\([^)]*\)\s*", " ", value)
    cleaned = cleaned.split(",")[0].strip()
    return " ".join(cleaned.split()).casefold()


def _pick_distractors(
    correct: str,
    pool: list[str],
    rng: random.Random,
    fallback_pool: list[str] | None = None,
) -> tuple[str, str] | None:
    correct_tokens = _meaning_tokens(correct)

    def _is_valid_distractor(item: str) -> bool:
        if not item or item == correct:
            return False
        if correct_tokens and (correct_tokens & _meaning_tokens(item)):
            return False
        return True

    candidates = [item for item in pool if _is_valid_distractor(item)]
    if len(candidates) < 2 and fallback_pool:
        seen = set(candidates) | {correct}
        for item in fallback_pool:
            if _is_valid_distractor(item) and item not in seen:
                candidates.append(item)
                seen.add(item)
    unique_candidates = list(dict.fromkeys(candidates))
    if len(unique_candidates) < 2:
        return None
    chosen = rng.sample(unique_candidates, 2)
    return chosen[0], chosen[1]


def _make_question(
    text: str,
    correct: str,
    wrong: tuple[str, str],
    explanation: str,
    rng: random.Random,
    subject: str = "",
) -> Question | None:
    text = _truncate(text, 280)
    correct_opt = _truncate(correct, 100)
    wrong_1 = _truncate(wrong[0], 100)
    wrong_2 = _truncate(wrong[1], 100)
    if not text or not correct_opt or len({correct_opt, wrong_1, wrong_2}) < 3:
        return None
    options = [correct_opt, wrong_1, wrong_2]
    rng.shuffle(options)
    return Question(
        text=text,
        options=(options[0], options[1], options[2]),
        answer=options.index(correct_opt),
        explanation=_truncate(explanation, 200),
        subject=subject or text.casefold(),
    )


def _build_vocab_questions(
    entries: list[dict],
    source_tag: str,
    rng: random.Random,
) -> list[Question]:
    all_uz = [_truncate(str(item["ozbekcha"]), 100) for item in entries if item.get("ozbekcha")]
    questions: list[Question] = []

    for item in entries:
        de = str(item.get("nemischa", "")).strip()
        uz = str(item.get("ozbekcha", "")).strip()
        if not de or not uz:
            continue

        sinonim = item.get("sinonim")
        misol = item.get("misol")
        extra = ""
        if sinonim:
            extra = f" (Sinonim: {sinonim})"
        elif misol:
            extra = f" Misol: {misol}"

        wrong_uz = _pick_distractors(_truncate(uz, 100), all_uz, rng)
        if wrong_uz:
            q = _make_question(
                text=de,
                correct=uz,
                wrong=wrong_uz,
                explanation=f'"{de}" — {uz}.{extra}',
                rng=rng,
                subject=f"vocab:{_normalize_term(de)}",
            )
            if q:
                questions.append(q)

    return questions


def _build_article_questions(
    entries: list[dict],
    source_tag: str,
    rng: random.Random,
) -> list[Question]:
    questions: list[Question] = []
    for item in entries:
        de = str(item.get("nemischa", "")).strip()
        uz = str(item.get("ozbekcha", "")).strip()
        match = re.match(r"^(der|die|das)\s+([A-ZÄÖÜ][^\s,/()]+)$", de)
        if not match or not uz:
            continue
        article, noun = match.group(1), match.group(2)
        wrong = tuple(art for art in _ARTICLES if art != article)
        q = _make_question(
            text=f'[Artikl | {source_tag}] "{noun}" ({uz}) otining artikli qaysi?',
            correct=article,
            wrong=(wrong[0], wrong[1]),
            explanation=f'To\'g\'ri artikl: {de} ({uz}).',
            rng=rng,
            subject=f"artikl:{noun.casefold()}",
        )
        if q:
            questions.append(q)
    return questions


def _load_db_a21_split(rng: random.Random) -> tuple[list[Question], list[Question]]:
    data = _load_json("db.json")
    vocab_questions: list[Question] = []
    grammar_questions: list[Question] = []

    for item in data.get("savollar", []):
        text = str(item["question"]).strip()
        text = re.sub(r"\s+so'zining o'zbekcha tarjimasi qaysi\?", "", text)
        text = re.sub(r"\s+so'zi nemis tilida qanday bo'ladi\?", "", text)
        text = re.sub(r"\s+fe'li ma'nosi:\s*", ": ", text).strip()
        options = list(dict.fromkeys(str(opt).strip() for opt in item["options"]))
        answer = str(item["answer"]).strip()
        if answer not in options or len(options) < 3:
            continue
        wrong = [opt for opt in options if opt != answer]
        explanation = str(item.get("explanation") or f"To'g'ri javob: {answer}.").strip()

        is_grammar = item.get("category") == "Grammatik"
        subject = ""
        if not is_grammar:
            quoted = re.search(r'"([^"]+)"', text)
            if quoted:
                word = quoted.group(1).strip()
                text = word
                subject = f"vocab:{_normalize_term(word)}"
        else:
            subject = f"db_grammar:{text.casefold()}"

        q = _make_question(
            text=text,
            correct=answer,
            wrong=(wrong[0], wrong[1]),
            explanation=explanation,
            rng=rng,
            subject=subject,
        )
        if not q:
            continue
        if is_grammar:
            grammar_questions.append(q)
        else:
            vocab_questions.append(q)

    return vocab_questions, grammar_questions


def _build_verben_vocab(
    verbs: list[dict],
    all_verbs: list[dict],
    rng: random.Random,
) -> list[Question]:
    uz_pool = [_truncate(str(v["ozbekcha"]), 100) for v in verbs]
    uz_fallback = [_truncate(str(v["ozbekcha"]), 100) for v in all_verbs]

    questions: list[Question] = []
    for verb in verbs:
        inf = str(verb["infinitiv_praesens"]).strip()
        praet = str(verb["praeteritum"]).strip()
        perf = str(verb["perfekt"]).strip()
        uz = str(verb["ozbekcha"]).strip()

        wrong_uz = _pick_distractors(_truncate(uz, 100), uz_pool, rng, uz_fallback)
        if wrong_uz:
            q = _make_question(
                text=inf,
                correct=uz,
                wrong=wrong_uz,
                explanation=f"{inf} — {uz} ({praet}, {perf}).",
                rng=rng,
                subject=f"vocab:{_normalize_term(inf)}",
            )
            if q:
                questions.append(q)

    return questions


def _build_verben_grammar(
    verbs: list[dict],
    all_verbs: list[dict],
    rng: random.Random,
) -> list[Question]:
    praet_pool = [_truncate(str(v["praeteritum"]), 100) for v in verbs]
    praet_fallback = [_truncate(str(v["praeteritum"]), 100) for v in all_verbs]
    perf_pool = [_truncate(str(v["perfekt"]), 100) for v in verbs]
    perf_fallback = [_truncate(str(v["perfekt"]), 100) for v in all_verbs]

    questions: list[Question] = []
    for verb in verbs:
        inf = str(verb["infinitiv_praesens"]).strip()
        praet = str(verb["praeteritum"]).strip()
        perf = str(verb["perfekt"]).strip()
        uz = str(verb["ozbekcha"]).strip()
        subj = f"verb_grammar:{_normalize_term(inf)}"

        wrong_praet = _pick_distractors(_truncate(praet, 100), praet_pool, rng, praet_fallback)
        if wrong_praet:
            q = _make_question(
                text=f'[Fe\'l] "{inf}" ({uz}) fe\'lining Präteritum shakli qaysi?',
                correct=praet,
                wrong=wrong_praet,
                explanation=f"{inf}: Präteritum = {praet}, Perfekt = {perf}.",
                rng=rng,
                subject=subj,
            )
            if q:
                questions.append(q)

        wrong_perf = _pick_distractors(_truncate(perf, 100), perf_pool, rng, perf_fallback)
        if wrong_perf:
            q = _make_question(
                text=f'[Fe\'l] "{inf}" ({uz}) fe\'lining Perfekt shakli qaysi?',
                correct=perf,
                wrong=wrong_perf,
                explanation=f"{inf}: Perfekt = {perf} ({uz}).",
                rng=rng,
                subject=subj,
            )
            if q:
                questions.append(q)

    return questions


def _build_predlog_split(
    level_data: dict,
    all_levels_data: dict[str, dict],
    rng: random.Random,
    part: int | None = None,
) -> tuple[list[Question], list[Question]]:
    all_meanings = []
    all_qisq_rhs = []
    for ldata in all_levels_data.values():
        for p in ldata.get("predloglar", []):
            all_meanings.append(_truncate(p["manosi"], 100))
        for key in ("vaqt_predloglari", "joy_yonalish_predloglari", "fel_sifat_birikmalar"):
            for item in ldata.get(key, []):
                all_meanings.append(_truncate(item["manosi"], 100))
        for q_item in ldata.get("qisqartmalar", []):
            if "=" in q_item["qisqartma"]:
                all_qisq_rhs.append(q_item["qisqartma"].split("=", 1)[1].strip())

    predloglar = list(level_data.get("predloglar", []))
    vaqt = list(level_data.get("vaqt_predloglari", []))
    joy = list(level_data.get("joy_yonalish_predloglari", []))
    birikmalar = list(level_data.get("fel_sifat_birikmalar", []))
    qisqartmalar = list(level_data.get("qisqartmalar", []))

    if part in (1, 2):
        predloglar = _split_half(predloglar, part)
        vaqt = _split_half(vaqt, part)
        joy = _split_half(joy, part)
        birikmalar = _split_half(birikmalar, part)
        qisqartmalar = _split_half(qisqartmalar, part)

    vocab_questions: list[Question] = []
    grammar_questions: list[Question] = []

    for item in predloglar:
        predlog = item["predlog"].strip()
        kelishik = item["kelishik"].strip()
        manosi = item["manosi"].strip()
        misol_text = ""
        if item.get("misollar"):
            m = item["misollar"][0]
            misol_text = f" Misol: {m['nemischa']} — {m['ozbekcha']}"

        wrong_man = _pick_distractors(_truncate(manosi, 100), all_meanings, rng)
        if wrong_man:
            q = _make_question(
                text=predlog,
                correct=manosi,
                wrong=wrong_man,
                explanation=f'"{predlog}" ({kelishik}) — {manosi}.{misol_text}',
                rng=rng,
                subject=f"vocab:{_normalize_term(predlog)}",
            )
            if q:
                vocab_questions.append(q)

        wrong_kel = _pick_distractors(kelishik, list(_KELISHIK_CHOICES), rng)
        if wrong_kel:
            q = _make_question(
                text=f'[Predlog] "{predlog}" predlogi qaysi kelishik bilan ishlatiladi?',
                correct=kelishik,
                wrong=wrong_kel,
                explanation=f'"{predlog}" ({manosi}) -> {kelishik}.{misol_text}',
                rng=rng,
                subject=f"predlog_kelishik:{_normalize_term(predlog)}",
            )
            if q:
                grammar_questions.append(q)

    for tag, items in (("Vaqt", vaqt), ("Joy/Yo'nalish", joy)):
        for item in items:
            tuzilma = item["tuzilma"].strip()
            manosi = item["manosi"].strip()
            wrong_man = _pick_distractors(_truncate(manosi, 100), all_meanings, rng)
            if wrong_man:
                q = _make_question(
                    text=tuzilma,
                    correct=manosi,
                    wrong=wrong_man,
                    explanation=f"{tuzilma}: {item['misol']}",
                    rng=rng,
                    subject=f"vocab:{tuzilma.casefold()}",
                )
                if q:
                    vocab_questions.append(q)

            if "+" in tuzilma:
                prep_part, case_part = (s.strip() for s in tuzilma.split("+", 1))
                case_map = {"Akk.": "Akkusativ", "Dat.": "Dativ", "Gen.": "Genitiv"}
                full_case = case_map.get(case_part)
                if full_case:
                    wrong_case = _pick_distractors(
                        full_case, ["Akkusativ", "Dativ", "Genitiv"], rng
                    )
                    if wrong_case:
                        q_case = _make_question(
                            text=f'[{tag}] "{prep_part}" ({manosi}) bu o\'rinda qaysi kelishik bilan keladi?',
                            correct=full_case,
                            wrong=wrong_case,
                            explanation=f"{tuzilma}: {item['misol']}",
                            rng=rng,
                            subject=f"prep_struct:{tuzilma.casefold()}",
                        )
                        if q_case:
                            grammar_questions.append(q_case)

    for item in birikmalar:
        birikma = item["birikma"].strip()
        manosi = item["manosi"].strip()
        wrong_man = _pick_distractors(_truncate(manosi, 100), all_meanings, rng)
        if wrong_man:
            q = _make_question(
                text=birikma,
                correct=manosi,
                wrong=wrong_man,
                explanation=f"{birikma}: {item['misol']}",
                rng=rng,
                subject=f"vocab:{birikma.casefold()}",
            )
            if q:
                vocab_questions.append(q)

        single_match = re.match(r"^(.+?)\s+([a-zäöüß]+)\s*\+\s*(Akk\.|Dat\.|Gen\.)$", birikma)
        if single_match:
            head, prep, case_abbr = single_match.groups()
            case_map = {"Akk.": "Akkusativ", "Dat.": "Dativ", "Gen.": "Genitiv"}
            full_case = case_map[case_abbr]
            subj = f"birikma:{birikma.casefold()}"
            wrong_prep = _pick_distractors(prep, list(_PREPOSITION_POOL), rng)
            if wrong_prep:
                q_prep = _make_question(
                    text=f'[Birikma] "{head} ___ + {case_abbr}" ({manosi}) to\'g\'ri predlogni tanlang:',
                    correct=prep,
                    wrong=wrong_prep,
                    explanation=f"{birikma}: {item['misol']}",
                    rng=rng,
                    subject=subj,
                )
                if q_prep:
                    grammar_questions.append(q_prep)

            wrong_case = _pick_distractors(full_case, ["Akkusativ", "Dativ", "Genitiv"], rng)
            if wrong_case:
                q_case = _make_question(
                    text=f'[Birikma] "{head} {prep}" qaysi kelishik bilan ishlatiladi?',
                    correct=full_case,
                    wrong=wrong_case,
                    explanation=f"{birikma}: {item['misol']}",
                    rng=rng,
                    subject=subj,
                )
                if q_case:
                    grammar_questions.append(q_case)

    for item in qisqartmalar:
        raw_q = item["qisqartma"].strip()
        if "=" not in raw_q:
            continue
        lhs, rhs = (part_s.strip() for part_s in raw_q.split("=", 1))
        wrong_rhs = _pick_distractors(rhs, all_qisq_rhs, rng)
        if wrong_rhs:
            q = _make_question(
                text=f'[Qisqartma] "{lhs}" birikmasining qisqartmasi qaysi?',
                correct=rhs,
                wrong=wrong_rhs,
                explanation=f"{raw_q}. Misol: {item['misol']}",
                rng=rng,
                subject=f"qisqartma:{lhs.casefold()}",
            )
            if q:
                grammar_questions.append(q)

    return vocab_questions, grammar_questions


def _deduplicate(questions: list[Question], unique_by_subject: bool = False) -> tuple[Question, ...]:
    seen_texts: set[str] = set()
    seen_subjects: set[str] = set()
    unique: list[Question] = []
    for question in questions:
        text_key = question.text.casefold()
        if text_key in seen_texts:
            continue
        subj_key = question.subject.casefold() if question.subject else ""
        if unique_by_subject and subj_key and subj_key in seen_subjects:
            continue
        if subj_key.startswith("artikl:") and subj_key in seen_subjects:
            continue
        seen_texts.add(text_key)
        if subj_key:
            seen_subjects.add(subj_key)
        unique.append(question)
    return tuple(unique)


def _load_all_questions() -> tuple[
    dict[str, dict[str, tuple[Question, ...]]],
    dict[str, tuple[Question, ...]],
]:
    rng = random.Random(20261210)

    a11_words = [w for d in _load_json("A1.1.json")["darslar"] for w in d["sozlar"]]
    a12_words = [w for d in _load_json("A1.2.json")["darslar"] for w in d["sozlar"]]
    a21_words = [w for d in _load_json("A2.1.json")["darslar"] for w in d["sozlar"]]
    a22_words = [w for d in _load_json("A2.2.json")["darslar"] for w in d["sozlar"]]

    arena_tests = _load_json("arena_A1.json")["testlar"]
    arena_part1 = [w for t in arena_tests[:5] for w in t["sozlar"]]
    arena_part2 = [w for t in arena_tests[5:] for w in t["sozlar"]]

    cornelsen_data = _load_json("Cornelsen_Grammatik_aktiv_A1-B1_lugat.json")["darajalar"]
    verben_data = _load_json("verben_A1_C2.json")["darajalar"]
    predlog_data = _load_json("predloglar_A1_C2.json")["darajalar"]

    all_verbs = [v for lvl_data in verben_data.values() for v in lvl_data["fellar"]]
    db_a21_vocab, db_a21_grammar = _load_db_a21_split(rng)

    corn_a1_1 = _split_half(cornelsen_data["A1"]["sozlar"], 1)
    corn_a1_2 = _split_half(cornelsen_data["A1"]["sozlar"], 2)
    corn_a2_1 = _split_half(cornelsen_data["A2"]["sozlar"], 1)
    corn_a2_2 = _split_half(cornelsen_data["A2"]["sozlar"], 2)
    corn_b1 = cornelsen_data["B1"]["sozlar"]

    verben_a1_1 = _split_half(verben_data["A1"]["fellar"], 1)
    verben_a1_2 = _split_half(verben_data["A1"]["fellar"], 2)
    verben_a2_1 = _split_half(verben_data["A2"]["fellar"], 1)
    verben_a2_2 = _split_half(verben_data["A2"]["fellar"], 2)

    p_a1_1_v, p_a1_1_g = _build_predlog_split(predlog_data["A1"], predlog_data, rng, part=1)
    p_a1_2_v, p_a1_2_g = _build_predlog_split(predlog_data["A1"], predlog_data, rng, part=2)
    p_a2_1_v, p_a2_1_g = _build_predlog_split(predlog_data["A2"], predlog_data, rng, part=1)
    p_a2_2_v, p_a2_2_g = _build_predlog_split(predlog_data["A2"], predlog_data, rng, part=2)
    p_b1_v, p_b1_g = _build_predlog_split(predlog_data["B1"], predlog_data, rng)
    p_b2_v, p_b2_g = _build_predlog_split(predlog_data["B2"], predlog_data, rng)
    p_c1_v, p_c1_g = _build_predlog_split(predlog_data["C1"], predlog_data, rng)
    p_c2_v, p_c2_g = _build_predlog_split(predlog_data["C2"], predlog_data, rng)

    vocab_raw: dict[str, list[Question]] = {
        "A1.1": (
            _build_vocab_questions(a11_words, "A1.1", rng)
            + _build_vocab_questions(arena_part1, "Arena A1", rng)
            + _build_vocab_questions(corn_a1_1, "Grammatik A1", rng)
            + _build_verben_vocab(verben_a1_1, all_verbs, rng)
            + p_a1_1_v
        ),
        "A1.2": (
            _build_vocab_questions(a12_words, "A1.2", rng)
            + _build_vocab_questions(arena_part2, "Arena A1", rng)
            + _build_vocab_questions(corn_a1_2, "Grammatik A1", rng)
            + _build_verben_vocab(verben_a1_2, all_verbs, rng)
            + p_a1_2_v
        ),
        "A2.1": (
            db_a21_vocab
            + _build_vocab_questions(a21_words, "A2.1", rng)
            + _build_vocab_questions(corn_a2_1, "Grammatik A2", rng)
            + _build_verben_vocab(verben_a2_1, all_verbs, rng)
            + p_a2_1_v
        ),
        "A2.2": (
            _build_vocab_questions(a22_words, "A2.2", rng)
            + _build_vocab_questions(corn_a2_2, "Grammatik A2", rng)
            + _build_verben_vocab(verben_a2_2, all_verbs, rng)
            + p_a2_2_v
        ),
        "B1": (
            _build_vocab_questions(corn_b1, "Grammatik B1", rng)
            + _build_verben_vocab(verben_data["B1"]["fellar"], all_verbs, rng)
            + p_b1_v
        ),
        "B2": (
            _build_verben_vocab(verben_data["B2"]["fellar"], all_verbs, rng)
            + p_b2_v
        ),
        "C1": (
            _build_verben_vocab(verben_data["C1"]["fellar"], all_verbs, rng)
            + p_c1_v
        ),
        "C2": (
            _build_verben_vocab(verben_data["C2"]["fellar"], all_verbs, rng)
            + p_c2_v
        ),
    }

    grammar_raw: dict[str, list[Question]] = {
        "A1.1": (
            _build_article_questions(a11_words, "A1.1", rng)
            + _build_article_questions(arena_part1, "Arena A1", rng)
            + _build_article_questions(corn_a1_1, "Grammatik A1", rng)
            + _build_verben_grammar(verben_a1_1, all_verbs, rng)
            + p_a1_1_g
        ),
        "A1.2": (
            _build_article_questions(a12_words, "A1.2", rng)
            + _build_article_questions(arena_part2, "Arena A1", rng)
            + _build_article_questions(corn_a1_2, "Grammatik A1", rng)
            + _build_verben_grammar(verben_a1_2, all_verbs, rng)
            + p_a1_2_g
        ),
        "A2.1": (
            db_a21_grammar
            + _build_article_questions(a21_words, "A2.1", rng)
            + _build_article_questions(corn_a2_1, "Grammatik A2", rng)
            + _build_verben_grammar(verben_a2_1, all_verbs, rng)
            + p_a2_1_g
        ),
        "A2.2": (
            _build_article_questions(a22_words, "A2.2", rng)
            + _build_article_questions(corn_a2_2, "Grammatik A2", rng)
            + _build_verben_grammar(verben_a2_2, all_verbs, rng)
            + p_a2_2_g
        ),
        "B1": (
            _build_article_questions(corn_b1, "Grammatik B1", rng)
            + _build_verben_grammar(verben_data["B1"]["fellar"], all_verbs, rng)
            + p_b1_g
        ),
        "B2": (
            _build_verben_grammar(verben_data["B2"]["fellar"], all_verbs, rng)
            + p_b2_g
        ),
        "C1": (
            _build_verben_grammar(verben_data["C1"]["fellar"], all_verbs, rng)
            + p_c1_g
        ),
        "C2": (
            _build_verben_grammar(verben_data["C2"]["fellar"], all_verbs, rng)
            + p_c2_g
        ),
    }

    by_category = {
        "vocab": {
            level: _deduplicate(items, unique_by_subject=True)
            for level, items in vocab_raw.items()
        },
        "grammar": {
            level: _deduplicate(items, unique_by_subject=False)
            for level, items in grammar_raw.items()
        },
    }
    combined = {
        level: _deduplicate(
            list(by_category["vocab"][level]) + list(by_category["grammar"][level]),
            unique_by_subject=False,
        )
        for level in LEVEL_LABELS
    }
    return by_category, combined


QUESTIONS_BY_CATEGORY, QUESTIONS_BY_LEVEL = _load_all_questions()
QUESTION_COUNTS: dict[str, int] = {
    level: len(questions) for level, questions in QUESTIONS_BY_LEVEL.items()
}
QUESTIONS: tuple[Question, ...] = QUESTIONS_BY_LEVEL["A2.1"]


def answer_question(question: Question, selected: int) -> bool:
    return selected == question.answer


def result_message(score: int, total: int) -> str:
    percent = round(score / total * 100) if total else 0
    if percent >= 80:
        level = "Ajoyib natija!"
    elif percent >= 60:
        level = "Yaxshi natija!"
    else:
        level = "Yana bir bor urinib ko'ring!"
    return f"{level}\n\nNatija: {score}/{total} ({percent}%)"
