from googletrans import Translator
import pyttsx3

translator = Translator()
engine = pyttsx3.init()

def translate_text(text, lang='en'):
    try:
        if not text.strip():
            return ''
        result = translator.translate(text, dest=lang)
        return result.text
    except Exception as e:
        print("Translation error:", e)
        return text

def speak_text(text):
    try:
        engine.say(text)
        engine.runAndWait()
    except Exception as e:
        print("Speech error:", e)
