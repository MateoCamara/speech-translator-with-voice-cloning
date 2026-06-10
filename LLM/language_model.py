import os
import time
import logging

from openai import OpenAI
from baseHandler import BaseHandler
from rich.console import Console

from debug_configuration import DEBUG_LOGGING

logger = logging.getLogger(__name__)
console = Console()

WHISPER_LANGUAGE_TO_LLM_LANGUAGE = {
    "en": "english",
    "fr": "french",
    "es": "spanish",
    "zh": "chinese",
    "ja": "japanese",
    "ko": "korean",
}

# Reverse lookup: full language name (as used in config) -> Whisper/Melo code.
LLM_LANGUAGE_TO_CODE = {name: code for code, name in WHISPER_LANGUAGE_TO_LLM_LANGUAGE.items()}


class LanguageModelHandler(BaseHandler):
    """
    Handles tasks for sentence validation and translation.
    """

    def setup(self,
              model_name="gpt-4o-mini",
              api_base_url=None,
              api_key_env="OPENAI_API_KEY",
              target_language="spanish",
              gen_kwargs={}):
        # The LLM backend is an OpenAI-compatible chat API. By default this is
        # OpenAI's gpt-4o-mini, but setting `api_base_url` (and a matching
        # `api_key_env`) in config.json points it at any compatible endpoint
        # (e.g. novita.ai serving LLaMA 3.3) with no code changes.
        self.model_name = model_name
        self.target_language = target_language
        self.language_code = LLM_LANGUAGE_TO_CODE.get(target_language.lower(), "es")
        self.client_openai = OpenAI(base_url=api_base_url, api_key=os.environ.get(api_key_env))
        self.start_time = time.time()
        # History of last 5 complete sentences for context (background only)
        self.complete_history = []


    def process(self, prompt):
        """
        Translate the incoming text and yield the result together with the
        target language code.
        """
        new_input = prompt[0].strip()
        logger.debug("Received new input: %s", new_input)

        translated_text = self.translate_text(new_input)
        self.update_history(translated_text)
        yield (translated_text, self.language_code)


    def update_history(self, sentence):
        """
        Updates the complete sentence history (stores only the last 5 entries).
        """
        self.complete_history.append(sentence)
        if len(self.complete_history) > 5:
            self.complete_history = self.complete_history[-5:]
        logger.debug("Updated complete history: %s", self.complete_history)

    def translate_text(self, text_to_translate):
        """
        Translate the given text from English into the configured target language.

        IMPORTANT:
         - The background context (previous complete sentences) is provided only as information to help with coherence.
         - Do NOT include the context text in the actual text to translate.
         - Follow the rules:
              * If the text is already in the target language, return it as is.
              * Translate any numbers or special characters into words (e.g., "4x4" → "four by four").
              * Spell out acronyms (e.g., "USA" → "U S A").
              * Consider that pronunciation errors may occur (e.g., "yawn" may sound like "yarn" or "young").
         - If the text is incomplete, translate as accurately as possible without adding extra content.

        Edge-cases considered:
         - Ensure that context is only used to understand the subject and is not part of the translation.
        """
        target = self.target_language.capitalize()
        # Build background context (only for understanding)
        context = ""
        if self.complete_history:
            context = "Context (for background only): " + " | ".join(self.complete_history) + "\n"

        translation_prompt = (
            f"""
            {context}
            You are an expert translator from English to {target}.
            IMPORTANT:
            - Translate ONLY the text provided after this instruction.
            - Do NOT include any of the context text in your translation.
            - Do not add any commentary or extra text; output only the translation.
            - If the text is already in {target}, return it as is.
            - Convert digits and special characters to words (e.g., "4x4" → "four by four", "3D" → "three dimensional").
            - Spell out acronyms (e.g., "USA" → "U S A").
            - Handle any pronunciation errors appropriately without adding information.

            Here is the text in English to translate: '{text_to_translate}'

            Translate it to {target}:
            """
        )
        logger.debug("Translation prompt: %s", translation_prompt)
        try:
            response = self.client_openai.chat.completions.create(
                model=self.model_name,
                messages=[{'role': 'user', 'content': translation_prompt}]
            )
            translated_text = response.choices[0].message.content.strip()
            logger.debug("Translated text: %s", translated_text)
            if DEBUG_LOGGING:
                os.makedirs("tests/latency", exist_ok=True)
                with open("tests/latency/translation.txt", "a", encoding="utf-8") as f:
                    f.write(" " + translated_text)
            return translated_text
        except Exception as e:
            logger.error("Error during translation: %s", str(e))
            return ""
