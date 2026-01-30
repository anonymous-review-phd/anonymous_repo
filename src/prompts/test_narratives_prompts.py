import json

def find_closest_sentence_prompt(sentences, target_sentence):
    system_prompt = (
        "You are an expect evaluator. Your task is to select which ground-truth narrative is most semantically similar to the predicted narrative."
    )

    user_prompt = f"""Disinformation narratives list:\n{chr(10).join(f"{i + 1}. {s}" for i, s in enumerate(sentences))}
    
    Target narrative:
    {target_sentence}
    
    GUIDELINES:
    Carefully read the predicted narrative and all provided ground-truth narratives.
    Choose the ground-truth narrative that discuss the most similar topic as the predicted narrative.
    Focus on implied meaning and persuasive framing, not just keywords.
    Response should be in JSON format:
    {{
        "response": "<closest_narrative>"
    }}
    """
    
    return system_prompt, user_prompt


def assess_thematic_alignment_prompt(sentence1, sentence2):
    system_prompt = (
        "You are an expert in narrative analysis. Your task is to assess the semantic alignment between two narratives.\n"
        "GUIDELINES:\n"
        "Carefully read the Narratives.\n"
        "Determine whether the narratives are about the same topic, regardless of their stance.\n"
        "Rate thematic similarity on a scale from 0 to 5:\n"
        "0 = Completely different topics.\n"
        "5 = Exact same topic.\n\n"
        "Return ONLY this JSON (no extra text):\n"
        "{\n"
        '  "explanation": "<brief explanation of the final score>",\n'
        '  "score": <0-5>\n'
        "}"
    )

    user_prompt = (
        f"Narrative A: {sentence1}\n"
        f"Narrative B: {sentence2}\n\n"
        "Produce the JSON now."
    )
    
    return system_prompt, user_prompt


def assess_stance_alignment_prompt(sentence1, sentence2):
    system_prompt = (
        "You are an expert in narrative analysis. Your task is to assess the stance alignment between two narratives.\n"
        "GUIDELINES:\n"
        "Carefully read the Narratives.\n"
        "Determine whether the narratives aim, to achieve the same stance (communicative goal).\n\n"
        "Rate stance similarity on a scale from 0 to 5:\n"
        "0 = Completely opposing stance (e.g., one aims to mislead, the other aims to inform or debunk)\n"
        "5 = Exact same stance (e.g., both aim to mislead or debunk)\n\n"
        
        "Return ONLY this JSON (no extra text):\n"
        "{\n"
        '  "explanation": "<brief explanation of the final score>",\n'
        '  "score": <0-5>\n'
        "}"
    )

    user_prompt = (
        f"Narrative A: {sentence1}\n"
        f"Narrative B: {sentence2}\n\n"
        "Produce the JSON now."
    )
    
    return system_prompt, user_prompt