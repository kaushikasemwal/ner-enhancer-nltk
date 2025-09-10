import argparse
from ner_enhancer.core import NerEnhancer

def main():
    parser = argparse.ArgumentParser(description="NER Enhancer using NLTK")
    parser.add_argument("text", type=str, help="Input text for NER")
    args = parser.parse_args()

    ner = NerEnhancer()
    entities = ner.extract_entities(args.text)

    if not entities:
        print("No named entities found.")
    else:
        for entity, label in entities:
            print(f"{entity} -> {label}")
