import os, re, json, time, inspect
from pathlib import Path
import numpy as np
import soundfile as sf
ROOT = Path(__file__).parent / "models"
SAMPLE_RATE = 16000
CONFIG = json.loads((ROOT / "config.json").read_text())
THRESHOLD = CONFIG["threshold"]
LEX = json.loads((ROOT / "improved_lexicon.json").read_text())
STRONG_PROFANITY = set(LEX["strong_profanity"])
AMBIGUOUS_PROFANITY = set(LEX["ambiguous_profanity"])
MERGED_SUFFIXES = set(LEX["merged_suffixes"])
INSULT_CONTEXT = set(LEX["insult_context"])
ANIMAL_CONTEXT = set(LEX["animal_context"])
PROFANITY_VARIANTS = LEX["profanity_variants"]
PHRASE_CORRECTIONS = {tuple(k.split()):v for k,v in LEX["phrase_corrections"].items()}
ALL_PROFANITY = STRONG_PROFANITY | AMBIGUOUS_PROFANITY

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'rt\s+|user|url', ' ', text)        # Remove Twitter artifacts
    text = re.sub(r'http\S+|www\S+', '', text)         # Remove URLs
    text = re.sub(r'[^a-z0-9\s]', ' ', text)           # Remove punctuation & emojis
    text = re.sub(r'\s+', ' ', text).strip()           # Normalize whitespace
    return text



def normalize_word(word):
    word = word.lower().strip()

    # Remove punctuation
    word = re.sub(r"[^\w]", "", word)

    return word


def match_profanity(word):
    word = normalize_word(word)

    # Exact match
    if word in ALL_PROFANITY:
        return word, "exact"

    # Slang variation
    if word in PROFANITY_VARIANTS:
        return PROFANITY_VARIANTS[word], "variant"

    # Handle merged words:
    # babilu -> babi
    # anjinglo -> anjing
    # goblokbanget -> goblok
    candidates = ALL_PROFANITY | set(PROFANITY_VARIANTS)

    for profanity in sorted(
        candidates,
        key=len,
        reverse=True
    ):

        if word.startswith(profanity):
            suffix = word[len(profanity):]

            if suffix in MERGED_SUFFIXES:
                canonical = PROFANITY_VARIANTS.get(
                    profanity,
                    profanity
                )

                return canonical, "merged"

    return None, None


def get_context(words, start_index, end_index, window=3):

    left = max(0, start_index - window)
    right = min(len(words), end_index + window + 1)

    return [
        words[i]["normalized"]
        for i in range(left, right)
        if not start_index <= i <= end_index
    ]


def contextual_decision(profanity, context, score, mode):

    if mode == "strict":
        return True

    if mode == "contextual":
        return score >= THRESHOLD

    if mode != "hybrid":
        raise ValueError("Unknown censorship mode.")

    # Strong profanity is always censored in hybrid mode
    if profanity in STRONG_PROFANITY:
        return True

    context_set = set(context)

    # Detect possible literal animal usage
    if (
        profanity in {"anjing", "babi", "monyet", "asu"}
        and context_set.intersection(ANIMAL_CONTEXT)
        and not context_set.intersection(INSULT_CONTEXT)
    ):
        return False

    # Explicit insulting context
    if context_set.intersection(INSULT_CONTEXT):
        return True

    # Otherwise use GRU contextual classification
    return score >= THRESHOLD


class Engine:
    def __init__(self):
        from faster_whisper import WhisperModel
        import tensorflow as tf
        from tensorflow.keras.preprocessing.text import tokenizer_from_json
        from tensorflow.keras.preprocessing.sequence import pad_sequences
        self.pad = pad_sequences
        self.models = {}
        self.load_model = tf.keras.models.load_model
        self.tokenizer = tokenizer_from_json((ROOT / "tokenizer.json").read_text())
        self.asr = WhisperModel(os.getenv("ASR_MODEL", "small"), device="cpu", compute_type="int8", cpu_threads=2)
        self.use_hotwords = True
        self.hotwords = ", ".join(sorted(ALL_PROFANITY))
    def select(self, model, mode):
        self.mode = mode
        if model not in self.models:
            self.models[model] = self.load_model(ROOT / (model + ".keras"), compile=False)
        self.classifier = self.models[model]
    def classify(self, text):
        x = self.pad(self.tokenizer.texts_to_sequences([clean_text(text)]), maxlen=CONFIG["max_len"], padding=CONFIG["padding"], truncating=CONFIG["truncating"])
        return float(self.classifier(x, training=False).numpy()[0,0])

    def transcribe(self, audio):

        options = {
            "language": "id",
            "task": "transcribe",
            "beam_size": 5,
            "temperature": 0.0,
            "word_timestamps": True,
            "condition_on_previous_text": False,
            "vad_filter": True,
            "initial_prompt": (
                "Percakapan informal bahasa Indonesia "
                "menggunakan bahasa gaul sehari-hari."
            )
        }

        # Compatibility check for hotwords
        supported = inspect.signature(
            self.asr.transcribe
        ).parameters

        if self.use_hotwords and "hotwords" in supported:
            options["hotwords"] = self.hotwords

        segments, info = self.asr.transcribe(
            audio,
            **options
        )

        return list(segments)


    def generate_bleep(
        self,
        audio,
        start,
        end,
        frequency=1000,
        volume=0.25
    ):

        start_sample = max(
            0,
            int(start * SAMPLE_RATE)
        )

        end_sample = min(
            len(audio),
            int(end * SAMPLE_RATE)
        )

        length = end_sample - start_sample

        if length <= 0:
            return

        t = np.arange(length) / SAMPLE_RATE

        tone = (
            volume *
            np.sin(2 * np.pi * frequency * t)
        ).astype(np.float32)

        # Fade edges to reduce clicking
        fade_length = min(
            int(0.005 * SAMPLE_RATE),
            length // 2
        )

        if fade_length > 0:
            tone[:fade_length] *= np.linspace(
                0, 1, fade_length
            )

            tone[-fade_length:] *= np.linspace(
                1, 0, fade_length
            )

        audio[start_sample:end_sample] = tone


    def process(self, audio, segments):

        started = time.perf_counter()

        audio = np.asarray(
            audio,
            dtype=np.float32
        )

        censored = audio.copy()


        transcript = " ".join(
            segment.text.strip()
            for segment in segments
        )

        words = []
        scores = []

        for segment in segments:

            score = self.classify(segment.text)
            scores.append(score)

            for word in segment.words or []:

                words.append({
                    "original": word.word.strip(),
                    "normalized": normalize_word(
                        word.word
                    ),
                    "start": float(word.start),
                    "end": float(word.end),
                    "confidence": float(
                        word.probability
                    ),
                    "score": score
                })

        events = []

        i = 0

        while i < len(words):

            current = words[i]

            profanity, match_type = match_profanity(
                current["normalized"]
            )

            end_index = i

            # Check known multi-word recognition errors.
            # Require additional evidence to avoid
            # automatically censoring ordinary speech.
            if profanity is None and i + 1 < len(words):

                following = words[i + 1]

                phrase = (
                    current["normalized"],
                    following["normalized"]
                )

                if phrase in PHRASE_CORRECTIONS:

                    context = get_context(
                        words, i, i + 1
                    )

                    nearby_profanity = any(
                        match_profanity(w)[0]
                        for w in context
                    )

                    close_timestamps = (
                        following["start"]
                        - current["end"] <= 0.35
                    )

                    if (
                        close_timestamps
                        and (
                            current["score"] >= THRESHOLD
                            or nearby_profanity
                        )
                    ):
                        profanity = PHRASE_CORRECTIONS[
                            phrase
                        ]

                        match_type = "phrase_correction"
                        end_index = i + 1

            if profanity is not None:

                context = get_context(
                    words,
                    i,
                    end_index
                )

                score = max(
                    w["score"]
                    for w in words[i:end_index + 1]
                )

                # Preserve context from merged suffixes
                if match_type == "merged":
                    context = context + ["lu"] if (
                        current["normalized"].endswith(
                            ("lu", "lo", "loe", "elu")
                        )
                    ) else context

                should_censor = contextual_decision(
                    profanity,
                    context,
                    score,
                    self.mode
                )

                if should_censor:

                    start = max(
                        0,
                        current["start"] - 0.05
                    )

                    end = min(
                        len(audio) / SAMPLE_RATE,
                        words[end_index]["end"] + 0.05
                    )

                    self.generate_bleep(
                        censored,
                        start,
                        end
                    )

                    events.append({
                        "original": " ".join(
                            w["original"]
                            for w in words[i:end_index + 1]
                        ),
                        "matched_profanity": profanity,
                        "match_type": match_type,
                        "start": round(start, 3),
                        "end": round(end, 3),
                        "asr_confidence": round(
                            min(
                                w["confidence"]
                                for w in words[
                                    i:end_index + 1
                                ]
                            ),
                            4
                        ),
                        "classifier_score": round(score, 4)
                    })

            i = end_index + 1

        elapsed = time.perf_counter() - started

        report = {
            "text": transcript,
            "events": events,
            "scores": scores,
            "words": words,
            "processing_seconds": elapsed
        }

        return censored, report
