import asyncio
import logging
import msvcrt
import os
import random
import socket
from dataclasses import dataclass, field
from pathlib import Path

from aiogram import Bot, Dispatcher, F, Router
from aiogram.exceptions import TelegramBadRequest, TelegramRetryAfter
from aiogram.filters import Command, CommandStart
from aiogram.types import CallbackQuery, InlineKeyboardButton, InlineKeyboardMarkup, Message, PollAnswer
from dotenv import dotenv_values, load_dotenv

from quiz_data import (
    CATEGORY_LABELS,
    LEVEL_LABELS,
    QUESTIONS_BY_CATEGORY,
    Question,
    answer_question,
    result_message,
)

load_dotenv(Path(__file__).with_name(".env"), override=True)
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

router = Router()
TEST_SIZES = (
    10, 15, 20, 30, 40, 50, 60, 70, 80, 90, 100,
    150, 200, 250, 300, 400, 500, 600, 700, 800, 900, 1000,
)
SECONDS_PER_QUESTION = 15


@dataclass
class UserQuiz:
    owner_id: int
    category: str
    level: str
    questions: tuple[Question, ...]
    chat_id: int
    participant: str
    started_at: float
    question_count: int
    question_index: int = 0
    score: int = 0
    streak: int = 0
    best_streak: int = 0
    mistakes: list[str] = field(default_factory=list)
    timer_task: asyncio.Task | None = field(default=None, repr=False)
    finished: bool = False
    poll_id: str | None = None
    answered_poll: bool = False
    transition_lock: asyncio.Lock = field(default_factory=asyncio.Lock, repr=False)
    message: Message | None = field(default=None, repr=False)
    participants: dict[int, "ParticipantProgress"] = field(default_factory=dict)


@dataclass
class ParticipantProgress:
    participant: str
    started_at: float
    score: int = 0
    streak: int = 0
    best_streak: int = 0
    answered_polls: set[str] = field(default_factory=set)


@dataclass(frozen=True)
class LeaderboardEntry:
    participant: str
    score: int
    elapsed_seconds: float
    question_count: int


quizzes: dict[int, UserQuiz] = {}
poll_quizzes: dict[str, UserQuiz] = {}
user_start_locks: dict[int, asyncio.Lock] = {}
_instance_lock_file = None
_instance_socket = None


def acquire_single_instance() -> None:
    global _instance_lock_file, _instance_socket
    _instance_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        _instance_socket.bind(("127.0.0.1", 47653))
        _instance_socket.listen(1)
    except OSError as error:
        _instance_socket.close()
        raise RuntimeError("Bot allaqachon boshqa oynada ishlayapti.") from error

    lock_path = Path(__file__).with_name(".bot.lock")
    _instance_lock_file = lock_path.open("a+")
    _instance_lock_file.seek(0)
    _instance_lock_file.write("1")
    _instance_lock_file.flush()
    try:
        msvcrt.locking(_instance_lock_file.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError as error:
        _instance_lock_file.close()
        _instance_socket.close()
        raise RuntimeError("Bot allaqachon boshqa oynada ishlayapti.") from error


def available_test_sizes(category: str, level: str) -> tuple[int, ...]:
    total = len(QUESTIONS_BY_CATEGORY[category][level])
    sizes = [size for size in TEST_SIZES if size <= total]
    if total > 0 and total not in sizes:
        sizes.append(total)
    return tuple(sizes)


def category_keyboard() -> InlineKeyboardMarkup:
    buttons = [
        InlineKeyboardButton(
            text=f"{label} ({sum(len(qs) for qs in QUESTIONS_BY_CATEGORY[category].values())} ta)",
            callback_data=f"cat:{category}",
        )
        for category, label in CATEGORY_LABELS.items()
    ]
    return InlineKeyboardMarkup(inline_keyboard=[[btn] for btn in buttons])


def level_keyboard(category: str) -> InlineKeyboardMarkup:
    level_bank = QUESTIONS_BY_CATEGORY[category]
    buttons = [
        InlineKeyboardButton(
            text=f"📘 {level} ({len(level_bank[level])} ta)",
            callback_data=f"level:{category}:{level}",
        )
        for level in LEVEL_LABELS
    ]
    rows = [buttons[i : i + 2] for i in range(0, len(buttons), 2)]
    rows.append([InlineKeyboardButton(text="⬅️ Bo'limlar", callback_data="catmenu")])
    return InlineKeyboardMarkup(inline_keyboard=rows)


def test_size_keyboard(category: str, level: str) -> InlineKeyboardMarkup:
    total = len(QUESTIONS_BY_CATEGORY[category][level])
    buttons = [
        InlineKeyboardButton(
            text=f"📚 Barchasi ({size} ta)" if size == total and size not in TEST_SIZES else f"📝 {size} ta",
            callback_data=f"size:{category}:{level}:{size}",
        )
        for size in available_test_sizes(category, level)
    ]
    rows = [buttons[i : i + 3] for i in range(0, len(buttons), 3)]
    rows.append([InlineKeyboardButton(text="⬅️ Darajalar", callback_data=f"cat:{category}")])
    return InlineKeyboardMarkup(inline_keyboard=rows)


def cancel_quiz_state(quiz: UserQuiz) -> None:
    quiz.finished = True
    if quiz.poll_id:
        poll_quizzes.pop(quiz.poll_id, None)
    if quiz.timer_task and not quiz.timer_task.done():
        quiz.timer_task.cancel()
    if quizzes.get(quiz.owner_id) is quiz:
        quizzes.pop(quiz.owner_id, None)


def start_quiz(
    user_id: int,
    category: str,
    level: str,
    chat_id: int,
    participant: str,
    question_count: int,
) -> UserQuiz:
    previous = quizzes.pop(user_id, None)
    if previous is not None:
        cancel_quiz_state(previous)

    question_bank = list(QUESTIONS_BY_CATEGORY[category][level])
    random_source = random.SystemRandom()
    random_source.shuffle(question_bank)

    distinct_questions: list[Question] = []
    overflow_questions: list[Question] = []
    seen_subjects: set[str] = set()
    for question in question_bank:
        subj = question.subject or question.text.casefold()
        if subj not in seen_subjects:
            seen_subjects.add(subj)
            distinct_questions.append(question)
        else:
            overflow_questions.append(question)

    ordered_bank = distinct_questions + overflow_questions
    selected_questions = ordered_bank[:question_count]
    shuffled_questions = []
    for question in selected_questions:
        options = list(question.options)
        correct_option = options[question.answer]
        random_source.shuffle(options)
        shuffled_questions.append(
            Question(
                text=question.text,
                options=(options[0], options[1], options[2]),
                answer=options.index(correct_option),
                explanation=question.explanation,
                subject=question.subject,
            )
        )
    quiz = UserQuiz(
        owner_id=user_id,
        category=category,
        level=level,
        questions=tuple(shuffled_questions),
        chat_id=chat_id,
        participant=participant,
        started_at=asyncio.get_running_loop().time(),
        question_count=len(shuffled_questions),
    )
    quizzes[user_id] = quiz
    return quiz


async def safe_edit_text(
    message: Message, text: str, reply_markup: InlineKeyboardMarkup | None = None
) -> None:
    try:
        await message.edit_text(text, reply_markup=reply_markup)
    except TelegramBadRequest as error:
        if "message is not modified" not in str(error).lower():
            logger.warning("Xabarni tahrirlashda xato: %s", error)


async def send_question(message: Message, quiz: UserQuiz) -> None:
    if quiz.finished:
        return
    question = quiz.questions[quiz.question_index]
    quiz.message = message
    while True:
        try:
            poll = await message.answer_poll(
                question=f"[{quiz.question_index + 1}/{len(quiz.questions)}] {question.text}",
                options=list(question.options),
                type="quiz",
                correct_option_id=question.answer,
                is_anonymous=False,
                open_period=SECONDS_PER_QUESTION,
                explanation=question.explanation,
            )
            break
        except TelegramRetryAfter as error:
            await asyncio.sleep(error.retry_after + 0.5)
            if quiz.finished:
                return
        except Exception as error:
            logger.exception("Savol yuborishda xatolik: %s", error)
            await finish_quiz(message, quiz)
            return

    if quiz.finished:
        return
    quiz.poll_id = poll.poll.id
    quiz.answered_poll = False
    poll_quizzes[poll.poll.id] = quiz
    quiz.timer_task = asyncio.create_task(question_timeout(message, quiz, poll.poll.id))


async def question_timeout(message: Message, quiz: UserQuiz, poll_id: str) -> None:
    try:
        await asyncio.sleep(SECONDS_PER_QUESTION)
    except asyncio.CancelledError:
        return
    async with quiz.transition_lock:
        if quiz.finished or quiz.poll_id != poll_id:
            return
        if not quiz.answered_poll:
            quiz.mistakes.append(quiz.questions[quiz.question_index].text)
        poll_quizzes.pop(poll_id, None)
        await next_question(message, quiz)


async def next_question(message: Message, quiz: UserQuiz) -> None:
    if quiz.finished:
        return
    if quiz.question_index >= len(quiz.questions) - 1:
        await finish_quiz(message, quiz)
        return
    quiz.question_index += 1
    await send_question(message, quiz)


async def finish_quiz(message: Message, quiz: UserQuiz) -> None:
    if quiz.finished:
        return
    cancel_quiz_state(quiz)
    quiz.question_index = len(quiz.questions)
    now = asyncio.get_running_loop().time()
    entries = [
        LeaderboardEntry(
            progress.participant,
            progress.score,
            now - progress.started_at,
            quiz.question_count,
        )
        for progress in quiz.participants.values()
    ]
    if not entries:
        entries.append(
            LeaderboardEntry(
                quiz.participant,
                quiz.score,
                now - quiz.started_at,
                quiz.question_count,
            )
        )
    entries.sort(key=lambda entry: (-entry.score, entry.elapsed_seconds))
    mistakes = f"\n❌ Xatolar/javobsiz: {len(quiz.mistakes)}" if quiz.mistakes else "\n✅ Xatolar yo'q!"
    category_title = CATEGORY_LABELS.get(quiz.category, quiz.category)
    if message.chat.type == "private":
        private_progress = next(iter(quiz.participants.values()), None)
        private_score = private_progress.score if private_progress else quiz.score
        private_best_streak = (
            private_progress.best_streak if private_progress else quiz.best_streak
        )
        result = (
            f"🏆 Test yakunlandi!\n"
            f"{category_title} • {quiz.level}\n\n"
            f"{result_message(private_score, len(quiz.questions))}"
            f"\n🔥 Eng uzun seriya: {private_best_streak}{mistakes}"
        )
    else:
        result = leaderboard_message(entries, quiz, message.chat.title)
    await message.answer(
        result,
        reply_markup=InlineKeyboardMarkup(
            inline_keyboard=[[InlineKeyboardButton(text="🔁 Yangi test", callback_data="restart")]]
        ),
    )


def leaderboard_message(
    entries: list[LeaderboardEntry], quiz: UserQuiz, chat_title: str | None
) -> str:
    category_title = CATEGORY_LABELS.get(quiz.category, quiz.category)
    test_title = chat_title or f"{quiz.level} test guruhi"
    lines = [
        f"🏁 “{test_title}” testi yakunlandi!",
        f"{category_title} • {quiz.level}",
        "",
        f"{quiz.question_count} ta savolga javob berildi",
        f"👥 Qatnashchilar: {len(entries)} ta",
        "",
    ]
    medals = {1: "🥇", 2: "🥈", 3: "🥉"}
    for place, entry in enumerate(entries[:20], start=1):
        prefix = medals.get(place, f"{place}.")
        minutes, seconds = divmod(int(entry.elapsed_seconds), 60)
        duration = f"{minutes} daqiqa {seconds} soniya" if minutes else f"{seconds:.1f} soniya"
        lines.append(f"{prefix} {entry.participant} - {entry.score} ({duration})")
    lines.extend(["", "🏆 G'oliblarni tabriklaymiz!"])
    return "\n".join(lines)


@router.message(CommandStart())
@router.message(Command("quiz"))
async def command_start(message: Message) -> None:
    vocab_total = sum(len(qs) for qs in QUESTIONS_BY_CATEGORY["vocab"].values())
    grammar_total = sum(len(qs) for qs in QUESTIONS_BY_CATEGORY["grammar"].values())
    await message.answer(
        "🇩🇪 Nemis tili test botiga xush kelibsiz!\n\n"
        f"📖 Lug'at: {vocab_total} ta savol\n"
        f"📐 Grammatika: {grammar_total} ta savol\n"
        f"⏱ Har bir savol uchun {SECONDS_PER_QUESTION} soniya\n"
        "🔘 Har bir savolda 3 ta variantdan to'g'risini tanlang\n\n"
        "Avval bo'limni tanlang:",
        reply_markup=category_keyboard(),
    )


@router.message(Command("stop"))
async def command_stop(message: Message) -> None:
    quiz = quizzes.pop(message.from_user.id, None) if message.from_user else None
    if quiz is None and message.chat.type != "private":
        for owner_id, active_quiz in list(quizzes.items()):
            if active_quiz.chat_id == message.chat.id and not active_quiz.finished:
                quiz = quizzes.pop(owner_id, None)
                break
    if quiz:
        cancel_quiz_state(quiz)
    await message.answer("🛑 Test to'xtatildi. Qayta boshlash uchun /quiz yuboring.")


@router.callback_query(F.data == "catmenu")
async def back_to_categories(callback: CallbackQuery) -> None:
    await callback.answer()
    if callback.message:
        await safe_edit_text(
            callback.message,
            "Bo'limni tanlang:",
            reply_markup=category_keyboard(),
        )


@router.callback_query(F.data.startswith("cat:"))
async def choose_category(callback: CallbackQuery) -> None:
    category = (callback.data or "").split(":", 1)[1]
    if category not in QUESTIONS_BY_CATEGORY:
        await callback.answer("Bo'lim topilmadi.", show_alert=True)
        return
    total = sum(len(qs) for qs in QUESTIONS_BY_CATEGORY[category].values())
    await callback.answer()
    if callback.message:
        await safe_edit_text(
            callback.message,
            f"{CATEGORY_LABELS[category]} ({total} ta savol)\n\n"
            "Darajani tanlang:",
            reply_markup=level_keyboard(category),
        )


@router.callback_query(F.data.startswith("level:"))
async def choose_level(callback: CallbackQuery) -> None:
    parts = (callback.data or "").split(":", 2)
    if len(parts) != 3:
        await callback.answer("Daraja topilmadi.", show_alert=True)
        return
    _, category, level = parts
    if category not in QUESTIONS_BY_CATEGORY or level not in QUESTIONS_BY_CATEGORY[category]:
        await callback.answer("Daraja topilmadi.", show_alert=True)
        return
    total = len(QUESTIONS_BY_CATEGORY[category][level])
    await callback.answer()
    if callback.message:
        await safe_edit_text(
            callback.message,
            f"{CATEGORY_LABELS[category]} • {LEVEL_LABELS[level]}\n"
            f"📦 Bazada {total} ta savol mavjud\n\n"
            f"⏱ Har bir savol: {SECONDS_PER_QUESTION} soniya\n"
            "Test uzunligini tanlang:",
            reply_markup=test_size_keyboard(category, level),
        )


@router.callback_query(F.data.startswith("size:"))
async def choose_test_size(callback: CallbackQuery) -> None:
    parts = (callback.data or "").split(":", 3)
    if len(parts) != 4:
        await callback.answer("Test hajmi noto'g'ri.", show_alert=True)
        return
    _, category, level, raw_count = parts
    try:
        question_count = int(raw_count)
    except ValueError:
        await callback.answer("Test hajmi noto'g'ri.", show_alert=True)
        return
    if category not in QUESTIONS_BY_CATEGORY or level not in QUESTIONS_BY_CATEGORY[category]:
        await callback.answer("Avval darajani tanlang.", show_alert=True)
        return
    if question_count not in available_test_sizes(category, level):
        await callback.answer("Test hajmi noto'g'ri.", show_alert=True)
        return
    if not callback.message:
        await callback.answer("Xabar topilmadi.", show_alert=True)
        return
    start_lock = user_start_locks.setdefault(callback.from_user.id, asyncio.Lock())
    async with start_lock:
        participant = (
            f"@{callback.from_user.username}"
            if callback.from_user.username
            else callback.from_user.full_name
        )
        quiz = start_quiz(
            callback.from_user.id,
            category,
            level,
            callback.message.chat.id,
            participant,
            question_count,
        )
        await callback.answer()
        await safe_edit_text(
            callback.message,
            f"{CATEGORY_LABELS[category]} • {LEVEL_LABELS[level]}\n\n"
            f"📝 Test: {quiz.question_count} ta savol\n"
            f"⏱ Har bir savol: {SECONDS_PER_QUESTION} soniya\n"
            "Test boshlandi! Omad tilayman.",
        )
        await send_question(callback.message, quiz)


@router.poll_answer()
async def process_poll_answer(poll_answer: PollAnswer) -> None:
    quiz = poll_quizzes.get(poll_answer.poll_id)
    if quiz is None:
        return
    async with quiz.transition_lock:
        if not poll_answer.option_ids or quiz.finished:
            return
        if quiz.question_index >= len(quiz.questions):
            return
        participant = poll_answer.user
        participant_name = (
            f"@{participant.username}"
            if participant.username
            else participant.full_name
        )
        progress = quiz.participants.setdefault(
            participant.id,
            ParticipantProgress(
                participant=participant_name,
                started_at=asyncio.get_running_loop().time(),
            ),
        )
        if poll_answer.poll_id in progress.answered_polls:
            return
        progress.answered_polls.add(poll_answer.poll_id)
        selected = poll_answer.option_ids[0]
        question = quiz.questions[quiz.question_index]
        quiz.answered_poll = True
        if selected != question.answer:
            progress.streak = 0
            if question.text not in quiz.mistakes:
                quiz.mistakes.append(question.text)
            return

        progress.score += 1
        progress.streak += 1
        progress.best_streak = max(progress.best_streak, progress.streak)
        quiz.score += 1
        quiz.streak += 1
        quiz.best_streak = max(quiz.best_streak, quiz.streak)
        # Keyingi savol faqat pollning 15 soniyalik open_period'i tugagach chiqadi.


@router.callback_query(F.data == "restart")
async def restart_quiz(callback: CallbackQuery) -> None:
    await callback.answer()
    if callback.message:
        await callback.message.answer("Bo'limni tanlang:", reply_markup=category_keyboard())


async def main() -> None:
    acquire_single_instance()
    token = os.getenv("BOT_TOKEN", "").strip().strip('"')
    if not token:
        token = dotenv_values(Path(__file__).with_name(".env")).get("BOT_TOKEN", "")
    if not token or token == "put_your_botfather_token_here":
        raise RuntimeError(
            "BOT_TOKEN topilmadi. .env fayliga BotFather bergan tokenni yozing."
        )

    bot = Bot(token=token)
    dispatcher = Dispatcher()
    dispatcher.include_router(router)
    await dispatcher.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
