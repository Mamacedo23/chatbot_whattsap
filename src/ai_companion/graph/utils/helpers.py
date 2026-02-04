import re

from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq

from ai_companion.modules.image.image_to_text import ImageToText
from ai_companion.modules.image.text_to_image import TextToImage
from ai_companion.modules.speech import TextToSpeech
from ai_companion.settings import settings

# Aquí podemos reemplazar ChatGroq por el modelo de OpenAI, cuando despleguemos el modelo.
def get_chat_model(temperature: float = 0.7):
    return ChatGroq(
        api_key=settings.GROQ_API_KEY,
        model_name=settings.TEXT_MODEL_NAME,
        temperature=temperature,
    )


def get_text_to_speech_module():
    return TextToSpeech()


def get_text_to_image_module():
    return TextToImage()


def get_image_to_text_module():
    return ImageToText()


def remove_asterisk_content(text: str) -> str:
    """Remove content between asterisks from the text."""
    return re.sub(r"\*.*?\*", "", text).strip()

""" 
    La clase a continuación sirve porque algunos modelos devuelven "hola", "mi nombre es", entonces para limpiar eso
    y quedarnos solo con la respuesta, creamos este parser que elimina cualquier contenido entre asteriscos, 
    incluyendo los asteriscos.
"""
class AsteriskRemovalParser(StrOutputParser): # Al heredar StrOutputParser, la clase sabe cómo recibir respuestas de un LLM.
    def parse(self, text): #Se ejecuta automáticamenente cuando el "chain" recibe el texto del modelo de IA.
        return remove_asterisk_content(super().parse(text))
