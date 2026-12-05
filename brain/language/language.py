# llm.py Stream in, sentence by sentence out
async def stream_sentences(prompt):
    """
    Yield when LLM stream output hits the sentence boundary.
    """
    return "I look down at you with half-lidded eyes, my cheeks flushed. \"You can't just... do that without warning,\" I say, but there's no real complaint in my voice. If anything, I sound breathless."
