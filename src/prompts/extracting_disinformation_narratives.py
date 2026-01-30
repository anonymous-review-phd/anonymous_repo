import random

def extracting_disinformation_narratives(documents):
    docs = list(documents)  # copy
    random.shuffle(docs)
    prompt = f"""
        Please review the following claims and create a succinct narrative that captures their shared intent.

        ### Claims:
        "{', '.join(docs)[:122800]}"

        ### INSTRUCTIONS:
        - Summarize the claims into a single narrative.
        - Ensure the narrative is clear, standalone, short.
        - The narrative should be easily understandable even for those unfamiliar with the topic.
        - Reflect the inherent perspective in the statements without indicating that it is false or true.
        - The narrative MUST reflect the inherent perspective behind claims, REGARDLESS of the TRUTH nor FALSEHOOD. 
        - It must be simple and concise, not longer than 15 words.
        
        ### IMPORTANT:
        - The narrative MUST reflect the inherent perspective behind claims, REGARDLESS of the TRUTH nor FALSEHOOD.     
        
        Return the output as a JSON object in the following format:

        {{
            "response": <narrative>
        }}
        """
    return prompt