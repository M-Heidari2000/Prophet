from typing import Dict, List

from math_answer_parser import compare_prediction


def process_results(doc: dict, results: List[str]) -> Dict[str, int]:
    response = results[0]
    answer_key = next(k for k in doc.keys() if k.lower() == "answer")
    target = str(doc[answer_key])
    parsed = compare_prediction(response, target)
    return {"exact_match": 1 if parsed.math_equivalent else 0}