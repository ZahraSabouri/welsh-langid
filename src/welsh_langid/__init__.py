"""Welsh / English language detection for short text."""
from .detect import detect_language, word_language, word_order_language

__all__ = ['detect_language', 'word_language', 'word_order_language']
__version__ = '0.2.0.dev0'
