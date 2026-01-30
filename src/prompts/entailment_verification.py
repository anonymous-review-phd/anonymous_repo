def entailment_verification(article, false_claim):
    prompt = f"""
    Evaluate a disinformation summary and a related news article to determine wheteher the article aligns with the intended message of the disinformation.

    ### Input
    Article: {article}
    Disinformation: {false_claim}


    If the article aligns with the intended message of the disinformation, return 1.
    If the article does not align with the intended message of the disinformation, return 0.

    ### Expected Output
    Provide a JSON object structured as follows:
    {{
        "result": 1 or 0
    }}
    """
    return prompt